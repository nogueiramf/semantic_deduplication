# Semantic Deduplication System

Sistema de deduplicação semântica para templates bancários com clustering automático e limpeza de dados.

## Funcionalidades

- 🧹 **Limpeza Automática**: Remove/substitui termos negativos
- 🎯 **Clustering HDBSCAN**: Agrupa templates similares automaticamente
- 🔄 **Deduplicação Semântica**: Remove duplicatas dentro de cada categoria
- 📊 **Visualizações**: Gráficos interativos e relatórios detalhados

## Instalação

```bash
# Criar ambiente virtual
python -m venv .venv

# Ativar (Windows)
.venv\Scripts\activate

# Instalar dependências
pip install streamlit pandas numpy scikit-learn sentence-transformers hdbscan umap-learn plotly matplotlib seaborn nltk transformers openai
```

## Uso

```bash
# Executar aplicação
.venv\Scripts\python.exe -m streamlit run main.py
```

Acesse: http://localhost:8501

## Formato dos Dados

CSV com colunas:
- `Pergunta ou Orientação`
- `Resposta ou aceite`

## Pipeline

1. Upload do arquivo CSV
2. Limpeza de termos negativos
3. Clustering automático com HDBSCAN
4. Deduplicação semântica por cluster
5. Download dos resultados finais