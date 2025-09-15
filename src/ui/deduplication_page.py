"""
Página de deduplicação
"""

import io
import pandas as pd
import streamlit as st

from ..config.settings import SIMILARITY_THRESHOLDS
from ..processors.deduplicator import SemanticDeduplicator
from ..utils.helpers import generate_filename, create_report_data, export_to_json
from .visualizations import Visualizer


class DeduplicationPage:
    """Página de deduplicação semântica"""

    def __init__(self):
        self.deduplicator = SemanticDeduplicator()
        self.visualizer = Visualizer()

    def render(self):
        st.markdown('<h2 class="section-header">🔄 Deduplicação Semântica</h2>',
                    unsafe_allow_html=True)

        if 'clustered_df' not in st.session_state:
            st.warning("⚠️ Por favor, execute o clustering primeiro.")
            return

        df_clustered = st.session_state.clustered_df
        embeddings = st.session_state.embeddings

        # Configurações de deduplicação
        threshold_option, threshold_value = self._render_deduplication_config(df_clustered)

        # Botão para executar deduplicação
        if st.button("🚀 Executar Deduplicação", type="primary", width='stretch'):
            with st.spinner("Executando deduplicação semântica..."):
                try:
                    df_deduplicated, dedup_stats = self.deduplicator.semantic_deduplication(
                        df_clustered,
                        embeddings,
                        similarity_threshold=threshold_value
                    )

                    st.session_state.deduplicated_df = df_deduplicated
                    st.session_state.dedup_stats = dedup_stats
                    st.session_state.threshold_option = threshold_option
                    st.session_state.threshold_value = threshold_value

                    st.success("✅ Deduplicação executada com sucesso!")

                except Exception as e:
                    st.error(f"❌ Erro durante a deduplicação: {e}")
                    return

        # Mostrar resultados se disponíveis
        if 'deduplicated_df' in st.session_state:
            self._show_deduplication_results()

    def _render_deduplication_config(self, df_clustered):
        """Renderiza configurações da deduplicação"""
        st.markdown("**⚙️ Configurações da Deduplicação**")

        col1, col2 = st.columns(2)

        with col1:
            threshold_option = st.selectbox(
                "Nível de Similaridade",
                options=list(SIMILARITY_THRESHOLDS.keys()),
                index=1,  # Balanceado como padrão
                help="Super Restritivo: Remove apenas duplicatas quase idênticas\n"
                     "Balanceado: Remove duplicatas muito similares\n"
                     "Agressivo: Remove duplicatas moderadamente similares"
            )

            threshold_value = SIMILARITY_THRESHOLDS[threshold_option]

        with col2:
            st.metric(
                "Limite de Similaridade",
                f"{threshold_value:.2f}",
                help=f"Pares com similaridade ≥ {threshold_value:.2f} serão considerados duplicatas"
            )

        # Mostrar estatísticas atuais
        self._render_current_stats(df_clustered)

        # Preview do impacto esperado
        self._render_impact_preview(threshold_option, threshold_value)

        return threshold_option, threshold_value

    def _render_current_stats(self, df_clustered):
        """Renderiza estatísticas atuais"""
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

    def _render_impact_preview(self, threshold_option, threshold_value):
        """Renderiza preview do impacto"""
        with st.expander("🔮 Preview do Impacto Esperado", expanded=False):
            behavior_map = {
                'Super Restritivo': 'Remove apenas duplicatas quase idênticas (>95% similares)',
                'Balanceado': 'Remove duplicatas muito similares (>88% similares)',
                'Agressivo': 'Remove duplicatas moderadamente similares (>80% similares)'
            }

            recommended_map = {
                'Super Restritivo': 'Preservar máxima diversidade',
                'Balanceado': 'Uso geral e templates bancários',
                'Agressivo': 'Máxima limpeza, pode remover variações legítimas'
            }

            st.markdown(f"""
            **Configuração Selecionada: {threshold_option}**

            - **Threshold:** {threshold_value:.2f}
            - **Comportamento:** {behavior_map[threshold_option]}
            - **Recomendado para:** {recommended_map[threshold_option]}
            """)

    def _show_deduplication_results(self):
        """Mostra resultados da deduplicação"""
        df_deduplicated = st.session_state.deduplicated_df
        dedup_stats = st.session_state.dedup_stats

        # Estatísticas principais
        self._render_deduplication_stats(dedup_stats)

        # Análise por cluster
        self._render_cluster_analysis(dedup_stats)

        # Comparação antes vs depois
        self._render_comparison_charts()

        # Download dos resultados finais
        self._render_final_download_section(df_deduplicated, dedup_stats)

        # Resumo final
        self._render_final_summary(df_deduplicated)

    def _render_deduplication_stats(self, dedup_stats):
        """Renderiza estatísticas da deduplicação"""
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

    def _render_cluster_analysis(self, dedup_stats):
        """Renderiza análise por cluster"""
        st.markdown("**📋 Impacto por Cluster:**")

        cluster_dedup_summary = self.deduplicator.get_cluster_dedup_summary(
            dedup_stats, st.session_state.clustered_df
        )

        cluster_dedup_df = pd.DataFrame(cluster_dedup_summary)
        st.dataframe(cluster_dedup_df, width='stretch')

        # Gráfico de impacto por cluster
        fig = self.visualizer.create_deduplication_impact_chart(cluster_dedup_df)
        st.plotly_chart(fig, width='stretch')

    def _render_comparison_charts(self):
        """Renderiza gráficos de comparação"""
        st.markdown('<h3 class="section-header">📈 Comparação Antes vs Depois</h3>',
                   unsafe_allow_html=True)

        comparison_data = pd.DataFrame({
            'Etapa': ['Original', 'Após Limpeza', 'Após Clustering', 'Após Deduplicação'],
            'Registros': [
                len(st.session_state.original_df) if 'original_df' in st.session_state else 0,
                len(st.session_state.processed_df) if 'processed_df' in st.session_state else 0,
                len(st.session_state.clustered_df),
                len(st.session_state.deduplicated_df)
            ]
        })

        fig = self.visualizer.create_pipeline_comparison_chart(comparison_data)
        st.plotly_chart(fig, width='stretch')

    def _render_final_download_section(self, df_deduplicated, dedup_stats):
        """Renderiza seção de download final"""
        st.markdown('<h3 class="section-header">💾 Download dos Resultados Finais</h3>',
                   unsafe_allow_html=True)

        # Preparar arquivo para download
        original_filename = st.session_state.original_filename
        final_filename = generate_filename(original_filename, 'final_processado')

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
            report_data = create_report_data(
                original_filename,
                st.session_state.threshold_value,
                st.session_state.threshold_option,
                st.session_state.get('cleaning_stats'),
                st.session_state.get('clustering_stats'),
                dedup_stats
            )

            report_json = export_to_json(report_data)
            report_filename = original_filename.replace('.csv', '_relatorio.json')

            st.download_button(
                label="📊 Baixar Relatório",
                data=report_json,
                file_name=report_filename,
                mime='application/json',
                width='stretch'
            )

    def _render_final_summary(self, df_deduplicated):
        """Renderiza resumo final"""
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