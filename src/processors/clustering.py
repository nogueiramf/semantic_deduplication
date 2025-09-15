"""
Módulo de clustering semântico
"""

import numpy as np
import pandas as pd
import streamlit as st
import hdbscan
import umap
from sentence_transformers import SentenceTransformer
from sklearn.metrics import silhouette_score

from ..config.settings import EMBEDDING_MODEL, HDBSCAN_CONFIG, UMAP_CONFIG
from ..utils.helpers import clean_text, calculate_adaptive_cluster_size


class SemanticClusterer:
    """Classe responsável pelo clustering semântico"""

    def __init__(self):
        self.embedding_model = self._load_embedding_model()

    @st.cache_resource
    def _load_embedding_model(_self):
        """Carrega modelo de embedding com cache"""
        try:
            model = SentenceTransformer(EMBEDDING_MODEL)
            return model
        except Exception as e:
            st.error(f"Erro ao carregar modelo de embedding: {e}")
            return None

    def perform_clustering(self, df, question_col, answer_col):
        """Executa clustering HDBSCAN"""

        # Preparar textos combinados
        combined_texts = []
        for _, row in df.iterrows():
            question = clean_text(str(row[question_col]))
            answer = clean_text(str(row[answer_col]))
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
            **UMAP_CONFIG
        )

        reduced_embeddings = reducer.fit_transform(embeddings)
        progress_bar.progress(0.6)

        # Clustering HDBSCAN
        st.text("Executando clustering...")
        min_cluster_size = calculate_adaptive_cluster_size(len(embeddings))

        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=max(2, min_cluster_size // 2),
            **HDBSCAN_CONFIG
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

    def generate_cluster_labels(self, df_clustered, sample_size=3):
        """Gera rótulos para clusters usando análise de palavras-chave"""

        cluster_labels_dict = {}

        for cluster_id in sorted(df_clustered['cluster_id'].unique()):
            if cluster_id == -1:
                cluster_labels_dict[cluster_id] = "Diversos/Não Categorizado"
                continue

            cluster_data = df_clustered[df_clustered['cluster_id'] == cluster_id]

            # Pegar amostras do cluster
            sample_data = cluster_data.head(sample_size)

            # Criar texto para análise
            samples_text = "\n".join([
                f"Pergunta: {row.iloc[0]}\nResposta: {row.iloc[1]}"
                for _, row in sample_data.iterrows()
            ])

            # Gerar rótulo baseado no conteúdo
            label = self._generate_simple_label(samples_text)
            cluster_labels_dict[cluster_id] = label

        return cluster_labels_dict

    def _generate_simple_label(self, text):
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