import streamlit as st
from modules.data_loader import load_uploaded_file, data_profile
from modules.data_cleaning import clean_dataframe
from modules.eda import descriptive_summary, frequency_table
from modules.visualizations import numeric_histogram, correlation_heatmap
from modules.hypothesis import run_independent_ttest, run_pearson, run_shapiro
from modules.regression import fit_ols
from modules.report import dataframe_to_excel

st.set_page_config(page_title="DataClean", page_icon="📊", layout="wide")

st.title("DataClean")
st.caption("Plataforma de análisis estadístico con Python")

if "df" not in st.session_state:
    st.session_state.df = None
if "clean_df" not in st.session_state:
    st.session_state.clean_df = None

with st.sidebar:
    st.header("Navegación")
    section = st.radio(
        "Selecciona un módulo",
        ["Inicio", "Cargar datos", "Preparar datos", "Análisis EDA",
         "Contraste de hipótesis", "Regresión", "Exportar resultados"]
    )
    st.divider()
    st.caption("Carga un archivo CSV o Excel para comenzar.")

if section == "Inicio":
    st.subheader("Entorno de trabajo")
    st.write(
        "DataClean permite importar datos, revisar su calidad, realizar análisis "
        "exploratorio, contrastar hipótesis y estimar modelos de regresión."
    )
    st.info("Comienza en 'Cargar datos'. Los módulos estadísticos se habilitarán cuando exista una base de datos.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Módulos", "6")
    c2.metric("Formatos", "CSV / XLSX")
    c3.metric("Entorno", "Python + Streamlit")

elif section == "Cargar datos":
    st.subheader("Importación de datos")
    uploaded = st.file_uploader("Selecciona un archivo CSV o Excel", type=["csv", "xlsx", "xls"])
    if uploaded:
        try:
            df = load_uploaded_file(uploaded)
            st.session_state.df = df
            st.session_state.clean_df = df.copy()
            st.success(f"Archivo cargado: {df.shape[0]} filas y {df.shape[1]} columnas.")
            st.dataframe(df.head(20), use_container_width=True)
            st.subheader("Perfil de los datos")
            st.dataframe(data_profile(df), use_container_width=True)
        except Exception as exc:
            st.error(f"No se pudo leer el archivo: {exc}")

elif section == "Preparar datos":
    st.subheader("Limpieza y preparación")
    if st.session_state.df is None:
        st.warning("Primero carga una base de datos.")
    else:
        df = st.session_state.df
        st.write("Resumen inicial")
        st.write({"Filas": len(df), "Columnas": len(df.columns),
                  "Duplicados": int(df.duplicated().sum()),
                  "Celdas faltantes": int(df.isna().sum().sum())})
        missing = st.selectbox("Tratamiento de valores faltantes",
                               ["Conservar", "Eliminar filas con faltantes", "Imputar numéricas con media y categóricas con moda"])
        drop_duplicates = st.checkbox("Eliminar filas duplicadas", value=True)
        if st.button("Aplicar limpieza", type="primary"):
            st.session_state.clean_df = clean_dataframe(
                df, missing_strategy=missing, drop_duplicates=drop_duplicates
            )
            st.success("Limpieza aplicada.")
        st.dataframe(st.session_state.clean_df.head(30), use_container_width=True)
        st.caption(f"Dimensiones actuales: {st.session_state.clean_df.shape}")

elif section == "Análisis EDA":
    st.subheader("Análisis exploratorio de datos")
    df = st.session_state.clean_df
    if df is None:
        st.warning("Primero carga una base de datos.")
    else:
        st.markdown("### Estadísticos descriptivos")
        st.dataframe(descriptive_summary(df), use_container_width=True)
        numeric_cols = df.select_dtypes(include="number").columns.tolist()
        categorical_cols = df.select_dtypes(exclude="number").columns.tolist()
        if categorical_cols:
            cat = st.selectbox("Variable categórica", categorical_cols)
            st.markdown("### Tabla de frecuencias")
            st.dataframe(frequency_table(df[cat]), use_container_width=True)
        if numeric_cols:
            num = st.selectbox("Variable numérica para histograma", numeric_cols)
            st.pyplot(numeric_histogram(df, num))
            if len(numeric_cols) >= 2:
                st.pyplot(correlation_heatmap(df[numeric_cols]))

elif section == "Contraste de hipótesis":
    st.subheader("Contraste de hipótesis")
    df = st.session_state.clean_df
    if df is None:
        st.warning("Primero carga una base de datos.")
    else:
        numeric_cols = df.select_dtypes(include="number").columns.tolist()
        if numeric_cols:
            alpha = st.number_input("Nivel de significancia (α)", min_value=0.001, max_value=0.20, value=0.05, step=0.01)
            test = st.selectbox("Prueba", ["Shapiro-Wilk (normalidad)", "t de Student independiente", "Correlación de Pearson"])
            if test == "Shapiro-Wilk (normalidad)":
                variable = st.selectbox("Variable", numeric_cols)
                if st.button("Ejecutar prueba"):
                    result = run_shapiro(df[variable], alpha)
                    st.json(result)
            elif test == "t de Student independiente":
                if len(numeric_cols) >= 1 and len(df.select_dtypes(exclude="number").columns) >= 1:
                    y = st.selectbox("Variable cuantitativa", numeric_cols)
                    group = st.selectbox("Variable de agrupación", df.select_dtypes(exclude="number").columns.tolist())
                    if st.button("Ejecutar prueba"):
                        result = run_independent_ttest(df, y, group, alpha)
                        st.json(result)
                else:
                    st.info("Se requiere una variable numérica y otra categórica.")
            else:
                if len(numeric_cols) >= 2:
                    x = st.selectbox("Variable X", numeric_cols)
                    y = st.selectbox("Variable Y", [c for c in numeric_cols if c != x])
                    if st.button("Ejecutar correlación"):
                        st.json(run_pearson(df, x, y, alpha))
                else:
                    st.info("Se requieren al menos dos variables numéricas.")
        else:
            st.info("No se encontraron variables numéricas.")

elif section == "Regresión":
    st.subheader("Modelo de regresión lineal")
    df = st.session_state.clean_df
    if df is None:
        st.warning("Primero carga una base de datos.")
    else:
        cols = df.select_dtypes(include="number").columns.tolist()
        if len(cols) >= 2:
            y = st.selectbox("Variable dependiente (Y)", cols)
            xs = st.multiselect("Variables independientes (X)", [c for c in cols if c != y])
            if st.button("Estimar modelo", type="primary"):
                if not xs:
                    st.error("Selecciona al menos una variable independiente.")
                else:
                    try:
                        model, summary_text, diagnostics = fit_ols(df, y, xs)
                        st.text(summary_text)
                        st.subheader("Diagnóstico básico")
                        st.json(diagnostics)
                    except Exception as exc:
                        st.error(f"No fue posible estimar el modelo: {exc}")
        else:
            st.info("Se requieren al menos dos variables numéricas.")

elif section == "Exportar resultados":
    st.subheader("Exportación de datos")
    df = st.session_state.clean_df
    if df is None:
        st.warning("Primero carga una base de datos.")
    else:
        st.download_button("Descargar base analizada en Excel",
                           data=dataframe_to_excel(df),
                           file_name="dataclean_resultados.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        st.download_button("Descargar base analizada en CSV",
                           data=df.to_csv(index=False).encode("utf-8-sig"),
                           file_name="dataclean_resultados.csv",
                           mime="text/csv")
