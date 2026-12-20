import pandas as pd

def clean_dataframe(df, missing_strategy="Conservar", drop_duplicates=True):
    """Devuelve una copia limpia; no modifica el dataframe original."""
    result = df.copy()
    if drop_duplicates:
        result = result.drop_duplicates()
    if missing_strategy == "Eliminar filas con faltantes":
        result = result.dropna()
    elif missing_strategy.startswith("Imputar"):
        for col in result.columns:
            if result[col].isna().any():
                if pd.api.types.is_numeric_dtype(result[col]):
                    value = result[col].mean()
                    result[col] = result[col].fillna(value)
                else:
                    mode = result[col].mode(dropna=True)
                    if not mode.empty:
                        result[col] = result[col].fillna(mode.iloc[0])
    return result
