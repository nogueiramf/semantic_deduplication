#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Sistema de Deduplicação Semântica - Versão Modular
=================================================

Sistema completo para:
1. Limpeza e remoção de termos negativos
2. Clustering com HDBSCAN e rotulação automática
3. Deduplicação semântica dentro de categorias

Autor: Sistema de Processamento de Dados
"""

import streamlit as st
import warnings
warnings.filterwarnings('ignore')

from src.config.settings import UI_CONFIG
from src.ui.pages import HomePage, DataCleaningPage
from src.ui.clustering_page import ClusteringPage
from src.ui.deduplication_page import DeduplicationPage


# Configuração da página
st.set_page_config(
    page_title=UI_CONFIG['page_title'],
    page_icon=UI_CONFIG['page_icon'],
    layout=UI_CONFIG['layout'],
    initial_sidebar_state=UI_CONFIG['initial_sidebar_state']
)

# CSS customizado
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f4e79;
        text-align: center;
        margin-bottom: 2rem;
        font-weight: bold;
    }
    .section-header {
        font-size: 1.8rem;
        color: #2c5aa0;
        border-bottom: 2px solid #2c5aa0;
        padding-bottom: 0.5rem;
        margin: 2rem 0 1rem 0;
    }
    .metric-container {
        background: linear-gradient(90deg, #f0f2f6 0%, #ffffff 100%);
        padding: 1rem;
        border-radius: 10px;
        border-left: 4px solid #2c5aa0;
        margin: 1rem 0;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        color: #155724;
        padding: 1rem;
        border-radius: 5px;
        margin: 1rem 0;
    }
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        color: #856404;
        padding: 1rem;
        border-radius: 5px;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)


def main():
    """Função principal da aplicação"""
    # Título principal
    st.markdown('<h1 class="main-header">🔄 Sistema de Deduplicação Semântica</h1>',
                unsafe_allow_html=True)

    # Sidebar para navegação
    st.sidebar.title("Navegação")
    page = st.sidebar.selectbox(
        "Selecione a etapa:",
        ["🏠 Início", "🧹 Limpeza de Dados", "🎯 Clustering", "🔄 Deduplicação"]
    )

    # Renderizar página selecionada
    if page == "🏠 Início":
        home_page = HomePage()
        home_page.render()
    elif page == "🧹 Limpeza de Dados":
        cleaning_page = DataCleaningPage()
        cleaning_page.render()
    elif page == "🎯 Clustering":
        clustering_page = ClusteringPage()
        clustering_page.render()
    elif page == "🔄 Deduplicação":
        deduplication_page = DeduplicationPage()
        deduplication_page.render()


if __name__ == "__main__":
    main()