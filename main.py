#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Aplicação de Processamento de Templates Bancários
================================================

Sistema completo para:
1. Limpeza e remoção de termos negativos
2. Clustering com HDBSCAN e rotulação automática
3. Deduplicação semântica dentro de categorias

Autor: Sistema de Processamento de Dados
"""

import streamlit as st
import pandas as pd
import numpy as np
import re
import io
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Bibliotecas para processamento de texto
import nltk
from collections import Counter
import unicodedata

# Bibliotecas para clustering
import hdbscan
import umap
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import normalize
from sklearn.metrics import silhouette_score

# Bibliotecas para visualização
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Bibliotecas para deduplicação
from sklearn.metrics.pairwise import cosine_similarity

# Bibliotecas para LLM (rotulação)
import openai
from transformers import pipeline

# Configuração da página
st.set_page_config(
    page_title="Processador de Templates Bancários",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS customizado
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f4e79;
        text-align: center;
        margin-bottom: 2rem;
        font-weight: bold;
    }
    .section-header {
        font-size: 1.8rem;
        color: #2c5aa0;
        border-bottom: 2px solid #2c5aa0;
        padding-bottom: 0.5rem;
        margin: 2rem 0 1rem 0;
    }
    .metric-container {
        background: linear-gradient(90deg, #f0f2f6 0%, #ffffff 100%);
        padding: 1rem;
        border-radius: 10px;
        border-left: 4px solid #2c5aa0;
        margin: 1rem 0;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        color: #155724;
        padding: 1rem;
        border-radius: 5px;
        margin: 1rem 0;
    }
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        color: #856404;
        padding: 1rem;
        border-radius: 5px;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Classe principal da aplicação
class BankingTemplateProcessor:
    def __init__(self):
        self.negative_terms = [
            'problema', 'inconveniente', 'transtorno', 'erro', 'complicado',
            'demorado', 'falha', 'crítico', 'insuficiente', 'insatisfeito',
            'insatisfeita', 'insatisfatório', 'ineficiente', 'instável',
            'instabilidade', 'bug', 'bugado', 'trava', 'travamento',
            'lento', 'lentidão'
        ]
        
        self.replacement_terms = {
            'problema': 'situação',
            'inconveniente': 'situação',
            'transtorno': 'situação',
            'erro': 'informação incorreta',
            'complicado': 'complexo',
            'demorado': 'que requer tempo',
            'falha': 'situação técnica',
            'crítico': 'importante',
            'insuficiente': 'limitado',
            'insatisfeito': 'que busca melhoria',
            'insatisfeita': 'que busca melhoria',
            'insatisfatório': 'que pode ser aprimorado',
            'ineficiente': 'que pode ser otimizado',
            'instável': 'variável',
            'instabilidade': 'variação',
            'bug': 'comportamento inesperado',
            'bugado': 'com comportamento inesperado',
            'trava': 'interrupção',
            'travamento': 'interrupção',
            'lento': 'que requer processamento',
            'lentidão': 'tempo de processamento'
        }
        
        self.similarity_thresholds = {
            'Super Restritivo': 0.95,
            'Balanceado': 0.88,
            'Agressivo': 0.80
        }
        
        # Carregar modelo de embedding
        self.embedding_model = self.load_embedding_model()
    
    @st.cache_resource
    def load_embedding_model(_self):
        """Carrega modelo de embedding com cache"""
        try:
            model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
            return model
        except Exception as e:
            st.error(f"Erro ao carregar modelo de embedding: {e}")
            return None
    
    def clean_text(self, text):
        """Limpa e normaliza texto"""
        if not isinstance(text, str):
            return str(text)
        
        # Normalizar texto
        text = text.lower().strip()
        text = re.sub(r'\s+', ' ', text)
        
        return text
    
    def remove_negative_terms(self, df, column_name='Resposta ou aceite'):
        """Remove termos negativos e gera estatísticas"""
        
        if column_name not in df.columns:
            st.error(f"Coluna '{column_name}' não encontrada no arquivo!")
            return None, None
        
        stats = {
            'total_rows': len(df),
            'terms_found': {},
            'total_replacements': 0,
            'rows_modified': 0
        }
        
        df_processed = df.copy()
        
        # Processar cada linha
        for idx, row in df_processed.iterrows():
            original_text = str(row[column_name])
            modified_text = original_text
            row_modified = False
            
            # Buscar e substituir cada termo negativo
            for negative_term in self.negative_terms:
                # Busca case-insensitive com word boundaries
                pattern = r'\b' + re.escape(negative_term) + r'\b'
                matches = re.findall(pattern, original_text, re.IGNORECASE)
                
                if matches:
                    replacement = self.replacement_terms.get(negative_term, '[termo removido]')
                    modified_text = re.sub(pattern, replacement, modified_text, flags=re.IGNORECASE)
                    
                    # Atualizar estatísticas
                    if negative_term not in stats['terms_found']:
                        stats['terms_found'][negative_term] = 0
                    stats['terms_found'][negative_term] += len(matches)
                    stats['total_replacements'] += len(matches)
                    row_modified = True
            
            # Atualizar dataframe se houve modificação
            if row_modified:
                df_processed.loc[idx, column_name] = modified_text
                stats['rows_modified'] += 1
        
        return df_processed, stats
    
    def perform_clustering(self, df, question_col, answer_col):
        """Executa clustering HDBSCAN"""
        
        # Preparar textos combinados
        combined_texts = []
        for _, row in df.iterrows():
            question = self.clean_text(str(row[question_col]))
            answer = self.clean_text(str(row[answer_col]))
            combined_text = f"pergunta: {question} resposta: {answer}"
            combined_texts.append(combined_text)
        
        # Gerar embeddings
        progress_bar = st.progress(0)
        st.text("Gerando embeddings...")
        
        embeddings = self.embedding_model.encode(combined_texts, show_progress_bar=False)
        progress_bar.progress(0.3)
        
        # Redução dimensional com UMAP
        st.text("Aplicando redução dimensional...")
        n_components = min(15, len(embeddings) // 3)
        n_neighbors = min(20, len(embeddings) // 3)
        
        reducer = umap.UMAP(
            n_components=n_components,
            n_neighbors=n_neighbors,
            min_dist=0.0,
            metric='cosine',
            random_state=42
        )
        
        reduced_embeddings = reducer.fit_transform(embeddings)
        progress_bar.progress(0.6)
        
        # Clustering HDBSCAN
        st.text("Executando clustering...")
        # HDBSCAN define automaticamente o número de clusters
        # Configurações otimizadas para textos bancários
        min_cluster_size = max(5, len(embeddings) // 20)  # Adaptativo baseado no tamanho dos dados
        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=max(2, min_cluster_size // 2),
            cluster_selection_method='eom',
            metric='euclidean'
        )
        
        cluster_labels = clusterer.fit_predict(reduced_embeddings)
        progress_bar.progress(1.0)
        
        # Preparar resultados
        df_clustered = df.copy()
        df_clustered['cluster_id'] = cluster_labels
        df_clustered['cluster_label'] = [f'cluster_{label}' if label != -1 else 'noise' 
                                        for label in cluster_labels]
        
        # Estatísticas de clustering
        unique_labels = np.unique(cluster_labels)
        n_clusters = len(unique_labels) - (1 if -1 in unique_labels else 0)
        n_noise = np.sum(cluster_labels == -1)
        
        clustering_stats = {
            'n_clusters': n_clusters,
            'n_noise': n_noise,
            'noise_ratio': n_noise / len(cluster_labels),
            'silhouette_score': silhouette_score(reduced_embeddings, cluster_labels) if n_clusters > 1 else 0
        }
        
        return df_clustered, clustering_stats, embeddings, reduced_embeddings
    
    def generate_cluster_labels_llm(self, df_clustered, sample_size=3):
        """Gera rótulos para clusters usando LLM"""
        
        cluster_labels_dict = {}
        
        for cluster_id in sorted(df_clustered['cluster_id'].unique()):
            if cluster_id == -1:
                cluster_labels_dict[cluster_id] = "Diversos/Não Categorizado"
                continue
            
            cluster_data = df_clustered[df_clustered['cluster_id'] == cluster_id]
            
            # Pegar amostras do cluster
            sample_data = cluster_data.head(sample_size)
            
            # Criar prompt para LLM
            samples_text = "\n".join([
                f"Pergunta: {row.iloc[0]}\nResposta: {row.iloc[1]}"
                for _, row in sample_data.iterrows()
            ])
            
            # Gerar rótulo baseado no conteúdo (versão simplificada)
            # Em uma implementação real, aqui seria feita a chamada para uma LLM
            label = self.generate_simple_label(samples_text)
            cluster_labels_dict[cluster_id] = label
        
        return cluster_labels_dict
    
    def generate_simple_label(self, text):
        """Gera rótulo simples baseado em palavras-chave"""
        text_lower = text.lower()
        
        # Categorias baseadas em palavras-chave
        categories = {
            'Atendimento': ['atendimento', 'cliente', 'suporte', 'ajuda', 'contato'],
            'Problemas Técnicos': ['sistema', 'aplicativo', 'site', 'tecnologia', 'acesso'],
            'Produtos e Serviços': ['conta', 'cartão', 'empréstimo', 'financiamento', 'investimento'],
            'Processos': ['processo', 'procedimento', 'documentação', 'solicitação', 'cadastro'],
            'Informações': ['informação', 'dados', 'consulta', 'orientação', 'esclarecimento']
        }
        
        # Contar ocorrências de palavras-chave
        category_scores = {}
        for category, keywords in categories.items():
            score = sum(text_lower.count(keyword) for keyword in keywords)
            category_scores[category] = score
        
        # Retornar categoria com maior score
        if max(category_scores.values()) > 0:
            return max(category_scores, key=category_scores.get)
        else:
            return "Diversos"
    
    def semantic_deduplication(self, df_clustered, embeddings, similarity_threshold=0.88):
        """Executa deduplicação semântica dentro de cada cluster"""
        
        unique_indices = []
        dedup_stats = {
            'total_original': len(df_clustered),
            'total_removed': 0,
            'cluster_details': {}
        }
        
        progress_bar = st.progress(0)
        clusters = sorted(df_clustered['cluster_id'].unique())
        
        for i, cluster_id in enumerate(clusters):
            cluster_data = df_clustered[df_clustered['cluster_id'] == cluster_id]
            cluster_indices = cluster_data.index.tolist()
            
            if len(cluster_data) <= 1:
                unique_indices.extend(cluster_indices)
                dedup_stats['cluster_details'][int(cluster_id)] = {
                    'original_size': len(cluster_data),
                    'unique_size': len(cluster_data),
                    'removed_count': 0
                }
            else:
                # Pegar embeddings do cluster
                cluster_embeddings = embeddings[cluster_indices]
                
                # Calcular similaridades
                similarity_matrix = cosine_similarity(cluster_embeddings)
                
                # Encontrar duplicatas
                to_remove = set()
                for j in range(len(similarity_matrix)):
                    for k in range(j + 1, len(similarity_matrix)):
                        if similarity_matrix[j][k] >= similarity_threshold:
                            # Manter o primeiro, remover o segundo
                            to_remove.add(k)
                
                # Indices únicos para este cluster
                cluster_unique_indices = [
                    cluster_indices[j] for j in range(len(cluster_indices))
                    if j not in to_remove
                ]
                
                unique_indices.extend(cluster_unique_indices)
                
                # Estatísticas
                removed_count = len(cluster_data) - len(cluster_unique_indices)
                dedup_stats['cluster_details'][int(cluster_id)] = {
                    'original_size': len(cluster_data),
                    'unique_size': len(cluster_unique_indices),
                    'removed_count': removed_count
                }
                dedup_stats['total_removed'] += removed_count
            
            progress_bar.progress((i + 1) / len(clusters))
        
        # Criar dataset final
        df_deduplicated = df_clustered.loc[unique_indices].copy()
        df_deduplicated = df_deduplicated.reset_index(drop=True)
        
        dedup_stats['total_unique'] = len(df_deduplicated)
        dedup_stats['deduplication_ratio'] = dedup_stats['total_removed'] / dedup_stats['total_original']
        
        return df_deduplicated, dedup_stats
    
    def create_visualizations(self, df_clustered, reduced_embeddings, clustering_stats):
        """Cria visualizações dos clusters"""
        
        # Preparar dados para visualização
        if len(reduced_embeddings[0]) > 2:
            # Reduzir para 2D para visualização
            reducer_2d = umap.UMAP(n_components=2, random_state=42)
            vis_embeddings = reducer_2d.fit_transform(reduced_embeddings)
        else:
            vis_embeddings = reduced_embeddings
        
        # Gráfico de clusters
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=['Visualização dos Clusters', 'Distribuição por Cluster', 
                          'Densidade dos Clusters', 'Estatísticas'],
            specs=[[{"type": "scatter"}, {"type": "bar"}],
                   [{"type": "histogram"}, {"type": "table"}]]
        )
        
        # Scatter plot dos clusters
        colors = px.colors.qualitative.Set3
        for i, cluster_id in enumerate(sorted(df_clustered['cluster_id'].unique())):
            cluster_mask = df_clustered['cluster_id'] == cluster_id
            cluster_points = vis_embeddings[cluster_mask]
            
            if len(cluster_points) > 0:
                fig.add_trace(
                    go.Scatter(
                        x=cluster_points[:, 0],
                        y=cluster_points[:, 1],
                        mode='markers',
                        name=f'Cluster {cluster_id}' if cluster_id != -1 else 'Noise',
                        marker=dict(color=colors[i % len(colors)], size=6),
                        opacity=0.7
                    ),
                    row=1, col=1
                )
        
        # Distribuição por cluster
        cluster_counts = df_clustered['cluster_id'].value_counts().sort_index()
        fig.add_trace(
            go.Bar(
                x=[f'Cluster {c}' if c != -1 else 'Noise' for c in cluster_counts.index],
                y=cluster_counts.values,
                name='Tamanho dos Clusters',
                marker_color='lightblue'
            ),
            row=1, col=2
        )
        
        # Histograma de distâncias
        if hasattr(df_clustered, 'distance_to_centroid'):
            fig.add_trace(
                go.Histogram(
                    x=df_clustered['distance_to_centroid'],
                    name='Distribuição de Distâncias',
                    marker_color='lightgreen'
                ),
                row=2, col=1
            )
        
        # Tabela de estatísticas
        stats_data = [
            ['Número de Clusters', clustering_stats['n_clusters']],
            ['Pontos de Ruído', clustering_stats['n_noise']],
            ['Taxa de Ruído', f"{clustering_stats['noise_ratio']:.2%}"],
            ['Silhouette Score', f"{clustering_stats['silhouette_score']:.3f}"]
        ]
        
        fig.add_trace(
            go.Table(
                header=dict(values=['Métrica', 'Valor']),
                cells=dict(values=list(zip(*stats_data)))
            ),
            row=2, col=2
        )
        
        fig.update_layout(height=800, showlegend=True, title_text="Análise de Clustering")
        
        return fig

# Função principal da aplicação
def main():
    # Título principal
    st.markdown('<h1 class="main-header">🏦 Processador de Templates Bancários</h1>', 
                unsafe_allow_html=True)
    
    # Inicializar o processador
    if 'processor' not in st.session_state:
        with st.spinner("Carregando modelo de processamento..."):
            st.session_state.processor = BankingTemplateProcessor()
    
    processor = st.session_state.processor
    
    # Sidebar para navegação
    st.sidebar.title("Navegação")
    page = st.sidebar.selectbox(
        "Selecione a etapa:",
        ["🏠 Início", "🧹 Limpeza de Dados", "🎯 Clustering", "🔄 Deduplicação"]
    )
    
    if page == "🏠 Início":
        show_home_page()
    elif page == "🧹 Limpeza de Dados":
        show_data_cleaning_page(processor)
    elif page == "🎯 Clustering":
        show_clustering_page(processor)
    elif page == "🔄 Deduplicação":
        show_deduplication_page(processor)

def show_home_page():
    """Página inicial"""
    st.markdown('<h2 class="section-header">Bem-vindo ao Sistema de Processamento</h2>', 
                unsafe_allow_html=True)
    
    st.markdown("""
    Este sistema oferece um pipeline completo para processamento de templates bancários:
    
    ### 📋 Funcionalidades Principais
    
    1. **🧹 Limpeza de Dados**
       - Remove termos negativos automaticamente
       - Substitui por equivalentes neutros
       - Gera estatísticas detalhadas
       - Download do arquivo processado
    
    2. **🎯 Clustering Inteligente**
       - Algoritmo HDBSCAN (não necessita número de clusters)
       - Rotulação automática das categorias
       - Visualizações interativas
       - Análise de densidade e qualidade
    
    3. **🔄 Deduplicação Semântica**
       - Remove duplicatas dentro das categorias
       - Três níveis de similaridade configuráveis
       - Preserva diversidade do conteúdo
       - Relatórios detalhados
    
    ### 🚀 Como Começar
    
    1. Prepare seu arquivo CSV com as colunas:
       - `Pergunta ou Orientação`
       - `Resposta ou aceite`
    
    2. Use o menu lateral para navegar entre as etapas
    
    3. Cada etapa gera downloads automáticos dos resultados
    
    ### 📊 Estatísticas Disponíveis
    - Contagem de termos removidos
    - Análise de clusters formados
    - Taxa de deduplicação por categoria
    - Métricas de qualidade dos agrupamentos
    """)
    
    # Área de upload na página inicial
    st.markdown('<h3 class="section-header">Upload do Arquivo</h3>', unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader(
        "Selecione seu arquivo CSV",
        type=['csv'],
        help="Arquivo deve conter as colunas: 'Pergunta ou Orientação' e 'Resposta ou aceite'"
    )
    
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file, encoding='utf-8')
            st.session_state.original_df = df
            st.session_state.original_filename = uploaded_file.name
            
            st.success(f"✅ Arquivo carregado com sucesso!")
            st.markdown(f"**Arquivo:** {uploaded_file.name}")
            st.markdown(f"**Registros:** {len(df):,}")
            st.markdown(f"**Colunas:** {', '.join(df.columns)}")
            
            # Preview dos dados
            st.markdown("**Preview dos dados:**")
            st.dataframe(df.head(), width='stretch')
            
            # Verificar colunas obrigatórias
            required_cols = ['Pergunta ou Orientação', 'Resposta ou aceite']
            missing_cols = [col for col in required_cols if col not in df.columns]
            
            if missing_cols:
                st.error(f"❌ Colunas obrigatórias não encontradas: {missing_cols}")
            else:
                st.success("✅ Todas as colunas obrigatórias estão presentes!")
                st.info("👉 Use o menu lateral para começar o processamento")
                
        except Exception as e:
            st.error(f"❌ Erro ao carregar arquivo: {e}")

def show_data_cleaning_page(processor):
    """Página de limpeza de dados"""
    st.markdown('<h2 class="section-header">🧹 Limpeza de Dados</h2>', 
                unsafe_allow_html=True)
    
    if 'original_df' not in st.session_state:
        st.warning("⚠️ Por favor, faça upload de um arquivo na página inicial primeiro.")
        return
    
    df = st.session_state.original_df
    
    # Mostrar termos que serão removidos
    with st.expander("📝 Termos Negativos que Serão Substituídos", expanded=False):
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Termos Originais:**")
            for term in processor.negative_terms:
                st.markdown(f"• {term}")
        
        with col2:
            st.markdown("**Substituições:**")
            for original, replacement in processor.replacement_terms.items():
                st.markdown(f"• {original} → {replacement}")
    
    # Botão para processar
    if st.button("🚀 Executar Limpeza", type="primary", width='stretch'):
        with st.spinner("Processando dados..."):
            df_processed, stats = processor.remove_negative_terms(df)
            
            if df_processed is not None:
                st.session_state.processed_df = df_processed
                st.session_state.cleaning_stats = stats
                
                # Mostrar estatísticas
                st.markdown('<h3 class="section-header">📊 Estatísticas de Processamento</h3>', 
                           unsafe_allow_html=True)
                
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("Total de Linhas", f"{stats['total_rows']:,}")
                
                with col2:
                    st.metric("Linhas Modificadas", f"{stats['rows_modified']:,}")
                
                with col3:
                    st.metric("Substituições", f"{stats['total_replacements']:,}")
                
                with col4:
                    modification_rate = stats['rows_modified'] / stats['total_rows'] * 100
                    st.metric("Taxa de Modificação", f"{modification_rate:.1f}%")
                
                # Detalhamento por termo
                if stats['terms_found']:
                    st.markdown("**Termos Encontrados e Substituídos:**")
                    
                    terms_df = pd.DataFrame([
                        {'Termo': term, 'Ocorrências': count, 'Substituído por': processor.replacement_terms.get(term, '[termo removido]')}
                        for term, count in stats['terms_found'].items()
                    ]).sort_values('Ocorrências', ascending=False)
                    
                    st.dataframe(terms_df, width='stretch')
                    
                    # Gráfico de barras
                    fig = px.bar(
                        terms_df.head(10),
                        x='Termo',
                        y='Ocorrências',
                        title='Top 10 Termos Mais Substituídos',
                        color='Ocorrências',
                        color_continuous_scale='blues'
                    )
                    fig.update_layout(xaxis_tickangle=-45)
                    st.plotly_chart(fig, width='stretch')
                
                # Preview dos dados processados
                st.markdown("**Comparação Antes vs Depois:**")
                
                # Mostrar algumas linhas que foram modificadas
                modified_indices = []
                for idx, row in df.iterrows():
                    if str(row['Resposta ou aceite']) != str(df_processed.iloc[idx]['Resposta ou aceite']):
                        modified_indices.append(idx)
                
                if modified_indices:
                    sample_indices = modified_indices[:5]  # Mostrar apenas 5 exemplos
                    
                    for idx in sample_indices:
                        st.markdown(f"**Exemplo {idx + 1}:**")
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            st.markdown("*Antes:*")
                            st.text(df.iloc[idx]['Resposta ou aceite'])
                        
                        with col2:
                            st.markdown("*Depois:*")
                            st.text(df_processed.iloc[idx]['Resposta ou aceite'])
                        
                        st.markdown("---")
                
                # Botão de download
                st.markdown('<h3 class="section-header">💾 Download dos Resultados</h3>', 
                           unsafe_allow_html=True)
                
                # Preparar arquivo para download
                original_filename = st.session_state.original_filename
                processed_filename = original_filename.replace('.csv', '_processado.csv')
                
                csv_buffer = io.StringIO()
                df_processed.to_csv(csv_buffer, index=False, encoding='utf-8')
                csv_data = csv_buffer.getvalue()
                
                st.download_button(
                    label="📥 Baixar Arquivo Processado",
                    data=csv_data,
                    file_name=processed_filename,
                    mime='text/csv',
                    width='stretch'
                )
                
                st.success("✅ Limpeza concluída com sucesso!")
                st.info("👉 Agora você pode prosseguir para a etapa de Clustering")

def show_clustering_page(processor):
    """Página de clustering"""
    st.markdown('<h2 class="section-header">🎯 Clustering com HDBSCAN</h2>', 
                unsafe_allow_html=True)
    
    if 'processed_df' not in st.session_state:
        st.warning("⚠️ Por favor, execute a limpeza de dados primeiro.")
        return
    
    df = st.session_state.processed_df
    
    # Configurações do clustering
    st.markdown("**⚙️ Configurações do Clustering**")
    st.info("💡 O HDBSCAN define automaticamente o número ideal de clusters baseado na densidade dos dados")

    use_llm_labeling = st.checkbox(
        "Usar rotulação automática",
        value=True,
        help="Gera rótulos descritivos para os clusters automaticamente"
    )
    
    # Botão para executar clustering
    if st.button("🎯 Executar Clustering", type="primary", width='stretch'):
        with st.spinner("Executando clustering HDBSCAN..."):
            try:
                df_clustered, clustering_stats, embeddings, reduced_embeddings = processor.perform_clustering(
                    df,
                    'Pergunta ou Orientação',
                    'Resposta ou aceite'
                )
                
                st.session_state.clustered_df = df_clustered
                st.session_state.clustering_stats = clustering_stats
                st.session_state.embeddings = embeddings
                st.session_state.reduced_embeddings = reduced_embeddings
                
                # Gerar rótulos se solicitado
                if use_llm_labeling:
                    with st.spinner("Gerando rótulos para clusters..."):
                        cluster_labels_dict = processor.generate_cluster_labels_llm(df_clustered)
                        
                        # Adicionar rótulos ao dataframe
                        df_clustered['categoria'] = df_clustered['cluster_id'].map(cluster_labels_dict)
                        st.session_state.clustered_df = df_clustered
                        st.session_state.cluster_labels = cluster_labels_dict
                
                st.success("✅ Clustering executado com sucesso!")
                
            except Exception as e:
                st.error(f"❌ Erro durante o clustering: {e}")
                return
    
    # Mostrar resultados se disponíveis
    if 'clustered_df' in st.session_state:
        df_clustered = st.session_state.clustered_df
        clustering_stats = st.session_state.clustering_stats
        
        # Estatísticas principais
        st.markdown('<h3 class="section-header">📊 Estatísticas do Clustering</h3>', 
                   unsafe_allow_html=True)
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Clusters Formados", clustering_stats['n_clusters'])
        
        with col2:
            st.metric("Pontos de Ruído", clustering_stats['n_noise'])
        
        with col3:
            noise_pct = clustering_stats['noise_ratio'] * 100
            st.metric("Taxa de Ruído", f"{noise_pct:.1f}%")
        
        with col4:
            st.metric("Silhouette Score", f"{clustering_stats['silhouette_score']:.3f}")
        
        # Análise detalhada por cluster
        st.markdown("**📋 Análise por Cluster:**")
        
        cluster_summary = []
        for cluster_id in sorted(df_clustered['cluster_id'].unique()):
            cluster_data = df_clustered[df_clustered['cluster_id'] == cluster_id]
            
            cluster_info = {
                'Cluster ID': cluster_id,
                'Nome': 'Ruído/Diversos' if cluster_id == -1 else f'Cluster {cluster_id}',
                'Tamanho': len(cluster_data),
                'Percentual': f"{len(cluster_data) / len(df_clustered) * 100:.1f}%"
            }
            
            if 'categoria' in df_clustered.columns:
                categoria = df_clustered[df_clustered['cluster_id'] == cluster_id]['categoria'].iloc[0]
                cluster_info['Categoria'] = categoria
            
            cluster_summary.append(cluster_info)
        
        cluster_summary_df = pd.DataFrame(cluster_summary)
        st.dataframe(cluster_summary_df, width='stretch')
        
        # Visualizações
        if 'reduced_embeddings' in st.session_state:
            st.markdown('<h3 class="section-header">📈 Visualizações</h3>', 
                       unsafe_allow_html=True)
            
            try:
                fig = processor.create_visualizations(
                    df_clustered, 
                    st.session_state.reduced_embeddings, 
                    clustering_stats
                )
                st.plotly_chart(fig, width='stretch')
            except Exception as e:
                st.warning(f"Não foi possível gerar visualizações: {e}")
        
        # Amostras por cluster
        st.markdown("**🔍 Amostras por Cluster:**")
        
        for cluster_id in sorted(df_clustered['cluster_id'].unique())[:5]:  # Mostrar apenas 5 primeiros clusters
            if cluster_id == -1:
                continue
                
            cluster_data = df_clustered[df_clustered['cluster_id'] == cluster_id]
            categoria = cluster_data['categoria'].iloc[0] if 'categoria' in cluster_data.columns else f'Cluster {cluster_id}'
            
            with st.expander(f"📂 {categoria} ({len(cluster_data)} itens)", expanded=False):
                sample_data = cluster_data.head(3)
                for idx, row in sample_data.iterrows():
                    st.markdown(f"**Pergunta:** {row['Pergunta ou Orientação']}")
                    st.markdown(f"**Resposta:** {row['Resposta ou aceite']}")
                    st.markdown("---")
        
        # Download dos resultados
        st.markdown('<h3 class="section-header">💾 Download dos Resultados</h3>', 
                   unsafe_allow_html=True)
        
        # Preparar arquivo para download
        original_filename = st.session_state.original_filename
        clustered_filename = original_filename.replace('.csv', '_clusterizado.csv')
        
        csv_buffer = io.StringIO()
        df_clustered.to_csv(csv_buffer, index=False, encoding='utf-8')
        csv_data = csv_buffer.getvalue()
        
        st.download_button(
            label="📥 Baixar Arquivo Clusterizado",
            data=csv_data,
            file_name=clustered_filename,
            mime='text/csv',
            width='stretch'
        )
        
        st.info("👉 Agora você pode prosseguir para a etapa de Deduplicação")

def show_deduplication_page(processor):
    """Página de deduplicação semântica"""
    st.markdown('<h2 class="section-header">🔄 Deduplicação Semântica</h2>', 
                unsafe_allow_html=True)
    
    if 'clustered_df' not in st.session_state:
        st.warning("⚠️ Por favor, execute o clustering primeiro.")
        return
    
    df_clustered = st.session_state.clustered_df
    embeddings = st.session_state.embeddings
    
    # Configurações de deduplicação
    st.markdown("**⚙️ Configurações da Deduplicação**")
    
    col1, col2 = st.columns(2)
    
    with col1:
        threshold_option = st.selectbox(
            "Nível de Similaridade",
            options=list(processor.similarity_thresholds.keys()),
            index=1,  # Balanceado como padrão
            help="Super Restritivo: Remove apenas duplicatas quase idênticas\n"
                 "Balanceado: Remove duplicatas muito similares\n"
                 "Agressivo: Remove duplicatas moderadamente similares"
        )
        
        threshold_value = processor.similarity_thresholds[threshold_option]
        
    with col2:
        st.metric(
            "Limite de Similaridade",
            f"{threshold_value:.2f}",
            help=f"Pares com similaridade ≥ {threshold_value:.2f} serão considerados duplicatas"
        )
    
    # Mostrar estatísticas atuais
    st.markdown("**📊 Estado Atual dos Dados:**")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Total de Registros", f"{len(df_clustered):,}")
    
    with col2:
        n_clusters = len(df_clustered['cluster_id'].unique()) - (1 if -1 in df_clustered['cluster_id'].unique() else 0)
        st.metric("Clusters Ativos", n_clusters)
    
    with col3:
        noise_count = len(df_clustered[df_clustered['cluster_id'] == -1])
        st.metric("Registros de Ruído", f"{noise_count:,}")
    
    # Preview do impacto esperado
    with st.expander("🔮 Preview do Impacto Esperado", expanded=False):
        st.markdown(f"""
        **Configuração Selecionada: {threshold_option}**
        
        - **Threshold:** {threshold_value:.2f}
        - **Comportamento:** {
            'Remove apenas duplicatas quase idênticas (>95% similares)' if threshold_option == 'Super Restritivo'
            else 'Remove duplicatas muito similares (>88% similares)' if threshold_option == 'Balanceado'
            else 'Remove duplicatas moderadamente similares (>80% similares)'
        }
        - **Recomendado para:** {
            'Preservar máxima diversidade' if threshold_option == 'Super Restritivo'
            else 'Uso geral e templates bancários' if threshold_option == 'Balanceado'
            else 'Máxima limpeza, pode remover variações legítimas'
        }
        """)
    
    # Botão para executar deduplicação
    if st.button("🚀 Executar Deduplicação", type="primary", width='stretch'):
        with st.spinner("Executando deduplicação semântica..."):
            try:
                df_deduplicated, dedup_stats = processor.semantic_deduplication(
                    df_clustered, 
                    embeddings, 
                    similarity_threshold=threshold_value
                )
                
                st.session_state.deduplicated_df = df_deduplicated
                st.session_state.dedup_stats = dedup_stats
                
                st.success("✅ Deduplicação executada com sucesso!")
                
            except Exception as e:
                st.error(f"❌ Erro durante a deduplicação: {e}")
                return
    
    # Mostrar resultados se disponíveis
    if 'deduplicated_df' in st.session_state:
        df_deduplicated = st.session_state.deduplicated_df
        dedup_stats = st.session_state.dedup_stats
        
        # Estatísticas principais
        st.markdown('<h3 class="section-header">📊 Resultados da Deduplicação</h3>', 
                   unsafe_allow_html=True)
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Registros Finais", f"{dedup_stats['total_unique']:,}")
        
        with col2:
            st.metric("Duplicatas Removidas", f"{dedup_stats['total_removed']:,}")
        
        with col3:
            dedup_rate = dedup_stats['deduplication_ratio'] * 100
            st.metric("Taxa de Deduplicação", f"{dedup_rate:.1f}%")
        
        with col4:
            reduction_rate = (dedup_stats['total_original'] - dedup_stats['total_unique']) / dedup_stats['total_original'] * 100
            st.metric("Redução Total", f"{reduction_rate:.1f}%")
        
        # Análise por cluster
        st.markdown("**📋 Impacto por Cluster:**")
        
        cluster_dedup_summary = []
        for cluster_id, details in dedup_stats['cluster_details'].items():
            cluster_name = 'Ruído/Diversos' if cluster_id == -1 else f'Cluster {cluster_id}'
            
            if 'categoria' in df_clustered.columns:
                categoria_row = df_clustered[df_clustered['cluster_id'] == cluster_id]
                if not categoria_row.empty:
                    cluster_name = categoria_row['categoria'].iloc[0]
            
            dedup_rate_cluster = (details['removed_count'] / details['original_size'] * 100) if details['original_size'] > 0 else 0
            
            cluster_dedup_summary.append({
                'Categoria': cluster_name,
                'Original': details['original_size'],
                'Final': details['unique_size'],
                'Removidas': details['removed_count'],
                'Taxa Dedup.': f"{dedup_rate_cluster:.1f}%"
            })
        
        cluster_dedup_df = pd.DataFrame(cluster_dedup_summary)
        cluster_dedup_df = cluster_dedup_df.sort_values('Removidas', ascending=False)
        st.dataframe(cluster_dedup_df, width='stretch')
        
        # Gráfico de impacto por cluster
        fig_impact = px.bar(
            cluster_dedup_df.head(10),
            x='Categoria',
            y='Removidas',
            title='Top 10 Clusters com Mais Duplicatas Removidas',
            color='Removidas',
            color_continuous_scale='reds'
        )
        fig_impact.update_layout(xaxis_tickangle=-45)
        st.plotly_chart(fig_impact, width='stretch')
        
        # Comparação antes vs depois
        st.markdown('<h3 class="section-header">📈 Comparação Antes vs Depois</h3>', 
                   unsafe_allow_html=True)
        
        comparison_data = pd.DataFrame({
            'Etapa': ['Original', 'Após Limpeza', 'Após Clustering', 'Após Deduplicação'],
            'Registros': [
                len(st.session_state.original_df) if 'original_df' in st.session_state else 0,
                len(st.session_state.processed_df) if 'processed_df' in st.session_state else 0,
                len(df_clustered),
                len(df_deduplicated)
            ]
        })
        
        fig_comparison = px.line(
            comparison_data,
            x='Etapa',
            y='Registros',
            title='Evolução do Dataset através do Pipeline',
            markers=True,
            line_shape='linear'
        )
        fig_comparison.update_layout(xaxis_tickangle=-45)
        st.plotly_chart(fig_comparison, width='stretch')
        
        # Exemplos de duplicatas removidas
        st.markdown("**🔍 Exemplos de Duplicatas Identificadas:**")
        st.info("Esta seção mostraria exemplos de pares identificados como duplicatas, "
                "mas requer implementação adicional para rastrear as duplicatas específicas.")
        
        # Download dos resultados finais
        st.markdown('<h3 class="section-header">💾 Download dos Resultados Finais</h3>', 
                   unsafe_allow_html=True)
        
        # Preparar arquivo para download
        original_filename = st.session_state.original_filename
        final_filename = original_filename.replace('.csv', '_final_processado.csv')
        
        csv_buffer = io.StringIO()
        df_deduplicated.to_csv(csv_buffer, index=False, encoding='utf-8')
        csv_data = csv_buffer.getvalue()
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.download_button(
                label="📥 Baixar Dataset Final",
                data=csv_data,
                file_name=final_filename,
                mime='text/csv',
                width='stretch'
            )
        
        with col2:
            # Preparar relatório em JSON
            def convert_to_serializable(obj):
                """Converte objetos NumPy para tipos serializáveis"""
                if hasattr(obj, 'item'):  # NumPy scalar
                    return obj.item()
                elif hasattr(obj, 'tolist'):  # NumPy array
                    return obj.tolist()
                elif isinstance(obj, dict):
                    return {k: convert_to_serializable(v) for k, v in obj.items()}
                elif isinstance(obj, (list, tuple)):
                    return [convert_to_serializable(v) for v in obj]
                else:
                    return obj

            # Limpar estatísticas antes de serializar
            clean_stats = {
                'limpeza': convert_to_serializable(st.session_state.cleaning_stats if 'cleaning_stats' in st.session_state else {}),
                'clustering': convert_to_serializable(st.session_state.clustering_stats if 'clustering_stats' in st.session_state else {}),
                'deduplicacao': convert_to_serializable(dedup_stats)
            }

            report_data = {
                'processamento': {
                    'timestamp': datetime.now().isoformat(),
                    'arquivo_original': st.session_state.original_filename,
                    'configuracoes': {
                        'threshold_deduplicacao': float(threshold_value),
                        'nivel_similaridade': threshold_option,
                        'clustering_automatico': True
                    }
                },
                'estatisticas': clean_stats
            }

            report_json = json.dumps(report_data, indent=2, ensure_ascii=False)
            report_filename = original_filename.replace('.csv', '_relatorio.json')
            
            st.download_button(
                label="📊 Baixar Relatório",
                data=report_json,
                file_name=report_filename,
                mime='application/json',
                width='stretch'
            )
        
        # Resumo final
        st.markdown('<div class="success-box">', unsafe_allow_html=True)
        st.markdown(f"""
        ### ✅ Pipeline Completo Executado com Sucesso!
        
        **Transformação dos Dados:**
        - **Arquivo Original:** {len(st.session_state.original_df):,} registros
        - **Após Limpeza:** {len(st.session_state.processed_df):,} registros
        - **Clusters Formados:** {st.session_state.clustering_stats['n_clusters']} categorias
        - **Dataset Final:** {len(df_deduplicated):,} registros únicos
        
        **Benefícios Alcançados:**
        - 🧹 Termos negativos neutralizados
        - 🎯 Conteúdo organizado em categorias semânticas
        - 🔄 Duplicatas removidas mantendo diversidade
        - 📊 Qualidade de dados significativamente melhorada
        """)
        st.markdown('</div>', unsafe_allow_html=True)

# Executar aplicação
if __name__ == "__main__":
    main()