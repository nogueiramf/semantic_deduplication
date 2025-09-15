# Sistema de Deduplicação Semântica

Sistema inteligente para processamento de templates de texto com clustering automático, limpeza de dados e deduplicação avançada.

## 🎯 Funcionalidades

- 🧹 **Limpeza Automática**: Remove/substitui termos negativos por equivalentes neutros
- 🎯 **Clustering HDBSCAN**: Agrupa templates similares automaticamente
- 🔄 **Deduplicação Semântica**: Remove duplicatas preservando diversidade
- 📊 **Visualizações**: Gráficos interativos e relatórios detalhados

## 🔬 Algoritmos Utilizados

### HDBSCAN (Hierarchical Density-Based Spatial Clustering)

**Por que escolhemos o HDBSCAN:**
- 🎯 **Não requer número pré-definido de clusters**: Determina automaticamente a quantidade ideal
- 🏔️ **Baseado em densidade**: Encontra clusters de formas arbitrárias, não apenas circulares
- 🔍 **Detecta outliers**: Identifica automaticamente pontos de ruído (dados atípicos)
- 📈 **Hierárquico**: Constrói árvore de clusters, permitindo análise em diferentes níveis
- 🎨 **Clusters de tamanhos variados**: Funciona bem com clusters grandes e pequenos
- 🧮 **Robusto a ruído**: Não força pontos ruidosos em clusters inadequados

### Deduplicação Semântica

**Algoritmo de Similaridade Cosseno:**
- 📐 **Medida de similaridade**: Calcula ângulo entre vetores de embedding dos textos
- 🎚️ **Três níveis configuráveis**:
  - **Super Restritivo (0.95)**: Remove apenas duplicatas quase idênticas
  - **Balanceado (0.88)**: Remove textos muito similares (recomendado)
  - **Agressivo (0.80)**: Remove textos moderadamente similares

**O que é removido:**
- ✂️ Textos com **conteúdo semântico praticamente idêntico**
- 🔄 Variações menores de **fraseologia ou pontuação**
- 📝 **Reformulações** que mantêm o mesmo significado central

**O que é preservado:**
- ✅ **Diversidade semântica** dentro de cada categoria
- 🎨 **Variações legítimas** de conteúdo
- 📚 **Diferentes contextos** ou nuances importantes
- 🔍 **Informações únicas** mesmo que similares

## 🛠️ Instalação

```bash
# Criar ambiente virtual
python -m venv .venv

# Ativar (Windows)
.venv\Scripts\activate

# Instalar dependências
pip install streamlit pandas numpy scikit-learn sentence-transformers hdbscan umap-learn plotly matplotlib seaborn nltk transformers openai
```

## 🚀 Uso

```bash
# Executar aplicação
.venv\Scripts\python.exe -m streamlit run main.py
```

Acesse: http://localhost:8501

## 📋 Formato dos Dados

CSV com colunas obrigatórias:
- `Pergunta ou Orientação`
- `Resposta ou aceite`

## 🔄 Pipeline de Processamento

1. **📤 Upload**: Carregamento do arquivo CSV
2. **🧹 Limpeza**: Remoção/substituição de termos negativos
3. **🎯 Clustering**: Agrupamento automático com HDBSCAN
4. **🏷️ Rotulação**: Categorização automática dos clusters
5. **🔄 Deduplicação**: Remoção de duplicatas semânticas por categoria
6. **📊 Relatórios**: Geração de métricas e visualizações
7. **💾 Download**: Resultados finais e relatórios em JSON

## 📈 Métricas Disponíveis

- **Taxa de limpeza**: Porcentagem de textos modificados
- **Qualidade do clustering**: Silhouette Score e distribuição
- **Eficiência da deduplicação**: Registros removidos por categoria
- **Redução total**: Comparativo do dataset original vs final