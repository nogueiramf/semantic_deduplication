"""
Módulo de deduplicação semântica
"""

import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity


class SemanticDeduplicator:
    """Classe responsável pela deduplicação semântica"""

    def __init__(self):
        pass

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

    def get_cluster_dedup_summary(self, dedup_stats, df_clustered):
        """Gera resumo da deduplicação por cluster"""
        cluster_summary = []

        for cluster_id, details in dedup_stats['cluster_details'].items():
            cluster_name = 'Ruído/Diversos' if cluster_id == -1 else f'Cluster {cluster_id}'

            if 'categoria' in df_clustered.columns:
                categoria_row = df_clustered[df_clustered['cluster_id'] == cluster_id]
                if not categoria_row.empty:
                    cluster_name = categoria_row['categoria'].iloc[0]

            dedup_rate_cluster = (details['removed_count'] / details['original_size'] * 100) if details['original_size'] > 0 else 0

            cluster_summary.append({
                'Categoria': cluster_name,
                'Original': details['original_size'],
                'Final': details['unique_size'],
                'Removidas': details['removed_count'],
                'Taxa Dedup.': f"{dedup_rate_cluster:.1f}%"
            })

        return sorted(cluster_summary, key=lambda x: x['Removidas'], reverse=True)