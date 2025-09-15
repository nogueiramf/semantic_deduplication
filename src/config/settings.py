"""
Configurações do sistema de deduplicação semântica
"""

# Termos negativos para limpeza
NEGATIVE_TERMS = [
    'problema', 'inconveniente', 'transtorno', 'erro', 'complicado',
    'demorado', 'falha', 'crítico', 'insuficiente', 'insatisfeito',
    'insatisfeita', 'insatisfatório', 'ineficiente', 'instável',
    'instabilidade', 'bug', 'bugado', 'trava', 'travamento',
    'lento', 'lentidão'
]

# Mapeamento de substituições
REPLACEMENT_TERMS = {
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

# Limites de similaridade para deduplicação
SIMILARITY_THRESHOLDS = {
    'Super Restritivo': 0.95,
    'Balanceado': 0.88,
    'Agressivo': 0.80
}

# Configurações do modelo de embedding
EMBEDDING_MODEL = 'paraphrase-multilingual-MiniLM-L12-v2'

# Configurações do HDBSCAN
HDBSCAN_CONFIG = {
    'cluster_selection_method': 'eom',
    'metric': 'euclidean'
}

# Configurações do UMAP
UMAP_CONFIG = {
    'min_dist': 0.0,
    'metric': 'cosine',
    'random_state': 42
}

# Colunas obrigatórias do CSV
REQUIRED_COLUMNS = ['Pergunta ou Orientação', 'Resposta ou aceite']

# Configurações da interface
UI_CONFIG = {
    'page_title': "Sistema de Deduplicação Semântica",
    'page_icon': "🔄",
    'layout': "wide",
    'initial_sidebar_state': "expanded"
}