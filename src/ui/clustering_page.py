"""
Página de clustering
"""

import io
import pandas as pd
import streamlit as st

from ..processors.clustering import SemanticClusterer
from ..utils.helpers import generate_filename
from .visualizations import Visualizer


class ClusteringPage:
    """Página de clustering"""

    def __init__(self):
        self.clusterer = SemanticClusterer()
        self.visualizer = Visualizer()

    def render(self):
        st.markdown('<h2 class="section-header">🎯 Clustering com HDBSCAN</h2>',
                    unsafe_allow_html=True)

        if 'processed_df' not in st.session_state:
            st.warning("⚠️ Por favor, execute a limpeza de dados primeiro.")
            return

        df = st.session_state.processed_df

        # Configurações do clustering
        self._render_clustering_config()

        # Botão para executar clustering
        if st.button("🎯 Executar Clustering", type="primary", width='stretch'):
            with st.spinner("Executando clustering HDBSCAN..."):
                try:
                    df_clustered, clustering_stats, embeddings, reduced_embeddings = self.clusterer.perform_clustering(
                        df,
                        'Pergunta ou Orientação',
                        'Resposta ou aceite'
                    )

                    st.session_state.clustered_df = df_clustered
                    st.session_state.clustering_stats = clustering_stats
                    st.session_state.embeddings = embeddings
                    st.session_state.reduced_embeddings = reduced_embeddings

                    # Gerar rótulos se solicitado
                    if st.session_state.get('use_llm_labeling', True):
                        with st.spinner("Gerando rótulos para clusters..."):
                            cluster_labels_dict = self.clusterer.generate_cluster_labels(df_clustered)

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
            self._show_clustering_results()

    def _render_clustering_config(self):
        """Renderiza configurações do clustering"""
        st.markdown("**⚙️ Configurações do Clustering**")
        st.info("💡 O HDBSCAN define automaticamente o número ideal de clusters baseado na densidade dos dados")

        use_llm_labeling = st.checkbox(
            "Usar rotulação automática",
            value=True,
            help="Gera rótulos descritivos para os clusters automaticamente"
        )

        st.session_state.use_llm_labeling = use_llm_labeling

    def _show_clustering_results(self):
        """Mostra resultados do clustering"""
        df_clustered = st.session_state.clustered_df
        clustering_stats = st.session_state.clustering_stats

        # Estatísticas principais
        self._render_clustering_stats(clustering_stats)

        # Análise detalhada por cluster
        self._render_cluster_analysis(df_clustered)

        # Visualizações
        self._render_visualizations(df_clustered, clustering_stats)

        # Amostras por cluster
        self._render_cluster_samples(df_clustered)

        # Download dos resultados
        self._render_download_section(df_clustered)

    def _render_clustering_stats(self, clustering_stats):
        """Renderiza estatísticas do clustering"""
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

    def _render_cluster_analysis(self, df_clustered):
        """Renderiza análise por cluster"""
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

    def _render_visualizations(self, df_clustered, clustering_stats):
        """Renderiza visualizações"""
        if 'reduced_embeddings' in st.session_state:
            st.markdown('<h3 class="section-header">📈 Visualizações</h3>',
                       unsafe_allow_html=True)

            try:
                fig = self.visualizer.create_clustering_visualizations(
                    df_clustered,
                    st.session_state.reduced_embeddings,
                    clustering_stats
                )
                st.plotly_chart(fig, width='stretch')
            except Exception as e:
                st.warning(f"Não foi possível gerar visualizações: {e}")

    def _render_cluster_samples(self, df_clustered):
        """Renderiza amostras por cluster"""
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

    def _render_download_section(self, df_clustered):
        """Renderiza seção de download"""
        st.markdown('<h3 class="section-header">💾 Download dos Resultados</h3>',
                   unsafe_allow_html=True)

        # Preparar arquivo para download
        original_filename = st.session_state.original_filename
        clustered_filename = generate_filename(original_filename, 'clusterizado')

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