import pandas as pd

def descriptive_summary(df):
    """Estadísticos descriptivos para variables numéricas."""
    numeric = df.select_dtypes(include="number")
    if numeric.empty:
        return pd.DataFrame()
    return numeric.describe().T.rename(columns={
        "count": "n", "mean": "Media", "std": "Desv. estándar",
        "min": "Mínimo", "25%": "Q1", "50%": "Mediana",
        "75%": "Q3", "max": "Máximo"
    })

def frequency_table(series):
    counts = series.value_counts(dropna=False)
    percentages = series.value_counts(dropna=False, normalize=True) * 100
    return pd.DataFrame({"Frecuencia": counts, "Porcentaje": percentages.round(2)})
