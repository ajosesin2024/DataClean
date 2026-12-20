import pandas as pd

def load_uploaded_file(uploaded_file):
    """Lee archivos CSV o Excel cargados desde Streamlit o Colab."""
    name = uploaded_file.name.lower()
    if name.endswith(".csv"):
        try:
            return pd.read_csv(uploaded_file)
        except UnicodeDecodeError:
            uploaded_file.seek(0)
            return pd.read_csv(uploaded_file, encoding="latin-1")
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(uploaded_file)
    raise ValueError("Formato no compatible. Utiliza CSV o Excel.")

def data_profile(df):
    return pd.DataFrame({
        "Variable": df.columns,
        "Tipo de dato": [str(x) for x in df.dtypes],
        "No nulos": [int(x) for x in df.notna().sum()],
        "Faltantes": [int(x) for x in df.isna().sum()],
        "Valores únicos": [int(df[c].nunique(dropna=True)) for c in df.columns]
    })
