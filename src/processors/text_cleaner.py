"""
Módulo de limpeza de texto
"""

import re
import pandas as pd
from ..config.settings import NEGATIVE_TERMS, REPLACEMENT_TERMS


class TextCleaner:
    """Classe responsável pela limpeza de textos"""

    def __init__(self):
        self.negative_terms = NEGATIVE_TERMS
        self.replacement_terms = REPLACEMENT_TERMS

    def remove_negative_terms(self, df, column_name='Resposta ou aceite'):
        """Remove termos negativos e gera estatísticas"""

        if column_name not in df.columns:
            raise ValueError(f"Coluna '{column_name}' não encontrada no arquivo!")

        stats = {
            'total_rows': len(df),
            'terms_found': {},
            'total_replacements': 0,
            'rows_modified': 0
        }

        df_processed = df.copy()

        # Processar cada linha
        for idx, row in df_processed.iterrows():
            original_text = str(row[column_name])
            modified_text = original_text
            row_modified = False

            # Buscar e substituir cada termo negativo
            for negative_term in self.negative_terms:
                # Busca case-insensitive com word boundaries
                pattern = r'\b' + re.escape(negative_term) + r'\b'
                matches = re.findall(pattern, original_text, re.IGNORECASE)

                if matches:
                    replacement = self.replacement_terms.get(negative_term, '[termo removido]')
                    modified_text = re.sub(pattern, replacement, modified_text, flags=re.IGNORECASE)

                    # Atualizar estatísticas
                    if negative_term not in stats['terms_found']:
                        stats['terms_found'][negative_term] = 0
                    stats['terms_found'][negative_term] += len(matches)
                    stats['total_replacements'] += len(matches)
                    row_modified = True

            # Atualizar dataframe se houve modificação
            if row_modified:
                df_processed.loc[idx, column_name] = modified_text
                stats['rows_modified'] += 1

        return df_processed, stats

    def get_modification_examples(self, df_original, df_processed, column_name, max_examples=5):
        """Retorna exemplos de modificações feitas"""
        examples = []

        for idx, row in df_original.iterrows():
            original_text = str(row[column_name])
            processed_text = str(df_processed.iloc[idx][column_name])

            if original_text != processed_text:
                examples.append({
                    'index': idx,
                    'original': original_text,
                    'processed': processed_text
                })

                if len(examples) >= max_examples:
                    break

        return examples