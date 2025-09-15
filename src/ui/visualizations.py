"""
Módulo de visualizações
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import umap


class Visualizer:
    """Classe responsável pelas visualizações"""

    def __init__(self):
        pass

    def create_clustering_visualizations(self, df_clustered, reduced_embeddings, clustering_stats):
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

        # Histograma de distâncias (se disponível)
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

    def create_terms_chart(self, terms_df):
        """Cria gráfico de termos substituídos"""
        fig = px.bar(
            terms_df.head(10),
            x='Termo',
            y='Ocorrências',
            title='Top 10 Termos Mais Substituídos',
            color='Ocorrências',
            color_continuous_scale='blues'
        )
        fig.update_layout(xaxis_tickangle=-45)
        return fig

    def create_deduplication_impact_chart(self, cluster_dedup_df):
        """Cria gráfico de impacto da deduplicação"""
        fig = px.bar(
            cluster_dedup_df.head(10),
            x='Categoria',
            y='Removidas',
            title='Top 10 Clusters com Mais Duplicatas Removidas',
            color='Removidas',
            color_continuous_scale='reds'
        )
        fig.update_layout(xaxis_tickangle=-45)
        return fig

    def create_pipeline_comparison_chart(self, comparison_data):
        """Cria gráfico de comparação do pipeline"""
        fig = px.line(
            comparison_data,
            x='Etapa',
            y='Registros',
            title='Evolução do Dataset através do Pipeline',
            markers=True,
            line_shape='linear'
        )
        fig.update_layout(xaxis_tickangle=-45)
        return fig