"""
Módulo das páginas da interface Streamlit
"""

import io
import pandas as pd
import streamlit as st

from ..config.settings import REQUIRED_COLUMNS, SIMILARITY_THRESHOLDS
from ..processors.text_cleaner import TextCleaner
from ..processors.clustering import SemanticClusterer
from ..processors.deduplicator import SemanticDeduplicator
from ..utils.helpers import generate_filename, create_report_data, export_to_json
from .visualizations import Visualizer


class HomePage:
    """Página inicial"""

    def render(self):
        st.markdown('<h2 class="section-header">Bem-vindo ao Sistema de Deduplicação Semântica</h2>',
                    unsafe_allow_html=True)

        # Botão de ajuda
        if st.button("ℹ️ Como Usar Este Sistema", key="help_button"):
            with st.expander("📖 Guia Completo do Sistema", expanded=True):
                st.markdown("""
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

        st.markdown("""
        ### 🔄 Sistema de Deduplicação Semântica

        Processe seus templates de texto através de um pipeline inteligente que combina:
        **limpeza automática**, **clustering semântico** e **deduplicação avançada**.

        ⬇️ **Faça o upload do seu arquivo CSV para começar**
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
                missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]

                if missing_cols:
                    st.error(f"❌ Colunas obrigatórias não encontradas: {missing_cols}")
                else:
                    st.success("✅ Todas as colunas obrigatórias estão presentes!")
                    st.info("👉 Use o menu lateral para começar o processamento")

            except Exception as e:
                st.error(f"❌ Erro ao carregar arquivo: {e}")


class DataCleaningPage:
    """Página de limpeza de dados"""

    def __init__(self):
        self.cleaner = TextCleaner()
        self.visualizer = Visualizer()

    def render(self):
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
                for term in self.cleaner.negative_terms:
                    st.markdown(f"• {term}")

            with col2:
                st.markdown("**Substituições:**")
                for original, replacement in self.cleaner.replacement_terms.items():
                    st.markdown(f"• {original} → {replacement}")

        # Botão para processar
        if st.button("🚀 Executar Limpeza", type="primary", width='stretch'):
            with st.spinner("Processando dados..."):
                df_processed, stats = self.cleaner.remove_negative_terms(df)

                if df_processed is not None:
                    st.session_state.processed_df = df_processed
                    st.session_state.cleaning_stats = stats

                    self._show_cleaning_results(df, df_processed, stats)

    def _show_cleaning_results(self, df_original, df_processed, stats):
        """Mostra resultados da limpeza"""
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
                {'Termo': term, 'Ocorrências': count, 'Substituído por': self.cleaner.replacement_terms.get(term, '[termo removido]')}
                for term, count in stats['terms_found'].items()
            ]).sort_values('Ocorrências', ascending=False)

            st.dataframe(terms_df, width='stretch')

            # Gráfico de barras
            fig = self.visualizer.create_terms_chart(terms_df)
            st.plotly_chart(fig, width='stretch')

        # Preview dos dados processados
        self._show_comparison_examples(df_original, df_processed)

        # Botão de download
        self._render_download_section(df_processed)

    def _show_comparison_examples(self, df_original, df_processed):
        """Mostra exemplos de comparação"""
        st.markdown("**Comparação Antes vs Depois:**")

        examples = self.cleaner.get_modification_examples(
            df_original, df_processed, 'Resposta ou aceite'
        )

        for i, example in enumerate(examples):
            st.markdown(f"**Exemplo {i + 1}:**")
            col1, col2 = st.columns(2)

            with col1:
                st.markdown("*Antes:*")
                st.text(example['original'])

            with col2:
                st.markdown("*Depois:*")
                st.text(example['processed'])

            st.markdown("---")

    def _render_download_section(self, df_processed):
        """Renderiza seção de download"""
        st.markdown('<h3 class="section-header">💾 Download dos Resultados</h3>',
                   unsafe_allow_html=True)

        # Preparar arquivo para download
        original_filename = st.session_state.original_filename
        processed_filename = generate_filename(original_filename, 'processado')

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