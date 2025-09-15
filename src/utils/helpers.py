"""
Funções auxiliares para o sistema de deduplicação semântica
"""

import re
import json
import numpy as np
from datetime import datetime


def clean_text(text):
    """Limpa e normaliza texto"""
    if not isinstance(text, str):
        return str(text)

    # Normalizar texto
    text = text.lower().strip()
    text = re.sub(r'\s+', ' ', text)

    return text


def convert_to_serializable(obj):
    """Converte objetos NumPy para tipos serializáveis JSON"""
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


def generate_filename(original_filename, suffix):
    """Gera nome de arquivo com sufixo"""
    return original_filename.replace('.csv', f'_{suffix}.csv')


def create_report_data(original_filename, threshold_value, threshold_option,
                      cleaning_stats, clustering_stats, dedup_stats):
    """Cria dados estruturados para relatório"""
    clean_stats = {
        'limpeza': convert_to_serializable(cleaning_stats or {}),
        'clustering': convert_to_serializable(clustering_stats or {}),
        'deduplicacao': convert_to_serializable(dedup_stats)
    }

    return {
        'processamento': {
            'timestamp': datetime.now().isoformat(),
            'arquivo_original': original_filename,
            'configuracoes': {
                'threshold_deduplicacao': float(threshold_value),
                'nivel_similaridade': threshold_option,
                'clustering_automatico': True
            }
        },
        'estatisticas': clean_stats
    }


def export_to_json(data, indent=2):
    """Exporta dados para JSON"""
    return json.dumps(data, indent=indent, ensure_ascii=False)


def calculate_adaptive_cluster_size(n_samples, min_size=5, ratio=20):
    """Calcula tamanho mínimo adaptativo para clusters"""
    return max(min_size, n_samples // ratio)