
# ============================================================
# DATACLEAN - SISTEMA DE DIAGNÓSTICO, LIMPIEZA Y ANÁLISIS
# Versión 2.0
# Aplicación: Streamlit Community Cloud
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import io
import os
import re
import warnings

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import (
    train_test_split,
    KFold,
    cross_validate
)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore")


# ============================================================
# 1. CONFIGURACIÓN GENERAL
# ============================================================

st.set_page_config(
    page_title="DataClean | Análisis de datos",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-title {
        font-size: 34px;
        font-weight: 700;
        color: #17365D;
    }

    .subtitle {
        font-size: 16px;
        color: #555555;
    }

    .section-title {
        color: #17365D;
        font-size: 24px;
        font-weight: 650;
    }

    div.stButton > button {
        width: 100%;
        border-radius: 7px;
        font-weight: 600;
    }

    .stMetric {
        background-color: #F3F6FA;
        padding: 12px;
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# 2. ESTADOS DE LA APLICACIÓN
# ============================================================

defaults = {
    "pagina": "Inicio",
    "df_original": None,
    "df_limpio": None,
    "limpieza_confirmada": False,
    "fuente": "Original",
    "df_analisis": None,
    "analisis_ejecutado": False,
    "resultados_modelos": None,
    "mejor_modelo": None,
    "modelo_entrenado": None,
    "columnas_modelo": None,
    "objetivo_modelo": None,
    "informe_latex": None,
    "nombre_archivo": None
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ============================================================
# 3. FUNCIONES AUXILIARES
# ============================================================

def cargar_archivo(archivo):

    extension = archivo.name.split(".")[-1].lower()

    if extension == "csv":
        try:
            return pd.read_csv(archivo)
        except UnicodeDecodeError:
            archivo.seek(0)
            return pd.read_csv(archivo, encoding="latin-1")

    elif extension in ["xlsx", "xls"]:
        return pd.read_excel(archivo)

    else:
        raise ValueError("Formato no compatible.")


def detectar_atipicos(df):

    resultados = []

    columnas = df.select_dtypes(include=np.number).columns

    for columna in columnas:

        datos = df[columna].dropna()

        if len(datos) < 4:
            continue

        q1 = datos.quantile(0.25)
        q3 = datos.quantile(0.75)
        iqr = q3 - q1

        limite_inferior = q1 - 1.5 * iqr
        limite_superior = q3 + 1.5 * iqr

        cantidad = (
            (datos < limite_inferior) |
            (datos > limite_superior)
        ).sum()

        resultados.append({
            "Variable": columna,
            "Atípicos": int(cantidad),
            "Límite inferior": round(limite_inferior, 3),
            "Límite superior": round(limite_superior, 3)
        })

    return pd.DataFrame(resultados)


def aplicar_limpieza(df, tratar_atipicos=True):

    df_clean = df.copy()

    # Eliminar duplicados
    df_clean = df_clean.drop_duplicates()

    # Imputación de datos faltantes
    for columna in df_clean.columns:

        if df_clean[columna].isna().sum() == 0:
            continue

        if pd.api.types.is_numeric_dtype(df_clean[columna]):

            mediana = df_clean[columna].median()

            if pd.notna(mediana):
                df_clean[columna] = df_clean[columna].fillna(mediana)

        else:

            moda = df_clean[columna].mode(dropna=True)

            if len(moda) > 0:
                df_clean[columna] = df_clean[columna].fillna(moda.iloc[0])

            else:
                df_clean[columna] = df_clean[columna].fillna(
                    "Sin información"
                )

    # Tratamiento de valores atípicos mediante límites IQR
    if tratar_atipicos:

        columnas = df_clean.select_dtypes(
            include=np.number
        ).columns

        for columna in columnas:

            datos = df_clean[columna].dropna()

            if len(datos) < 4:
                continue

            q1 = datos.quantile(0.25)
            q3 = datos.quantile(0.75)
            iqr = q3 - q1

            if iqr == 0:
                continue

            limite_inferior = q1 - 1.5 * iqr
            limite_superior = q3 + 1.5 * iqr

            df_clean[columna] = df_clean[columna].clip(
                lower=limite_inferior,
                upper=limite_superior
            )

    return df_clean


def obtener_fuente():

    if st.session_state.fuente == "Original":
        return st.session_state.df_original

    return st.session_state.df_limpio


def bytes_excel(df):

    buffer = io.BytesIO()

    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Datos")

    return buffer.getvalue()


def bytes_csv(df):

    return df.to_csv(index=False).encode("utf-8-sig")


def escapar_latex(texto):

    texto = str(texto)

    reemplazos = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}"
    }

    for original, reemplazo in reemplazos.items():
        texto = texto.replace(original, reemplazo)

    return texto


def tabla_latex(df):

    if df is None or df.empty:
        return "No hay resultados disponibles."

    copia = df.copy()

    copia.columns = [
        escapar_latex(c) for c in copia.columns
    ]

    for columna in copia.columns:
        copia[columna] = copia[columna].apply(
            lambda x: escapar_latex(x)
        )

    return copia.to_latex(
        index=False,
        escape=False,
        longtable=True
    )


# ============================================================
# 4. GENERACIÓN DEL INFORME LATEX
# ============================================================

def generar_informe(df, fuente, resultados=None):

    filas, columnas = df.shape

    faltantes = int(df.isna().sum().sum())
    duplicados = int(df.duplicated().sum())

    descriptivos = df.describe(
        include="all"
    ).round(3)

    fecha = pd.Timestamp.now().strftime("%d/%m/%Y")

    latex = r"""
\documentclass[12pt,a4paper]{article}

\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage[spanish]{babel}
\usepackage{geometry}
\usepackage{booktabs}
\usepackage{longtable}
\usepackage{float}
\usepackage{graphicx}
\usepackage{xcolor}
\usepackage{array}
\usepackage{setspace}
\usepackage{hyperref}

\geometry{margin=2.5cm}
\onehalfspacing

\definecolor{azul}{RGB}{23,54,93}

\hypersetup{
    colorlinks=true,
    linkcolor=azul,
    urlcolor=azul
}

\begin{document}

\begin{titlepage}
\centering

\vspace*{2cm}

{\Huge\bfseries\color{azul} DATACLEAN\par}

\vspace{0.5cm}

{\Large Informe técnico de análisis de datos\par}

\vspace{2cm}

{\large Diagnóstico, limpieza, exploración y modelamiento predictivo\par}

\vfill

{\large Fecha de elaboración: """ + escapar_latex(fecha) + r"""\par}

\vspace{0.5cm}

{\large Fuente analizada: """ + escapar_latex(fuente) + r"""\par}

\vspace{1cm}

\end{titlepage}

\tableofcontents
\newpage

\section{Introducción}

El presente informe documenta el proceso de diagnóstico,
preparación, exploración y análisis de una base de datos
mediante la aplicación DataClean.

\section{Descripción de la base de datos}

\begin{itemize}
    \item Número de observaciones: """ + str(filas) + r"""
    \item Número de variables: """ + str(columnas) + r"""
    \item Valores faltantes: """ + str(faltantes) + r"""
    \item Registros duplicados: """ + str(duplicados) + r"""
    \item Fuente seleccionada: """ + escapar_latex(fuente) + r"""
\end{itemize}

\section{Estadística descriptiva}

""" + tabla_latex(descriptivos.reset_index()) + r"""

\section{Resultados del modelamiento predictivo}

"""

    if resultados is not None and not resultados.empty:

        latex += tabla_latex(resultados)

    else:

        latex += (
            "No se ejecutaron modelos predictivos "
            "en el análisis seleccionado."
        )

    latex += r"""

\section{Consideraciones metodológicas}

Los resultados dependen de la calidad de los datos,
la selección de variables y los procedimientos estadísticos
aplicados.

Las predicciones representan estimaciones estadísticas
y no constituyen resultados garantizados. Asimismo,
la importancia predictiva de una variable no demuestra
una relación causal.

\section{Conclusiones}

El análisis permite identificar las características
generales de la base de datos y documentar los
procedimientos de preparación y modelamiento realizados.

\end{document}
"""

    return latex


# ============================================================
# 5. MODELOS DE REGRESIÓN
# ============================================================

def construir_modelos():

    return {
        "Regresión lineal múltiple": LinearRegression(),

        "Ridge": Ridge(alpha=1.0),

        "Lasso": Lasso(alpha=0.01, max_iter=10000),

        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            random_state=42,
            n_jobs=-1
        ),

        "Extra Trees": ExtraTreesRegressor(
            n_estimators=200,
            random_state=42,
            n_jobs=-1
        ),

        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=100,
            random_state=42
        ),

        "HistGradient Boosting": HistGradientBoostingRegressor(
            max_iter=100,
            random_state=42
        )
    }


def entrenar_modelos(df, objetivo, predictores):

    datos = df[predictores + [objetivo]].copy()

    datos[objetivo] = pd.to_numeric(
        datos[objetivo],
        errors="coerce"
    )

    datos = datos.dropna(subset=[objetivo])

    X = datos[predictores]
    y = datos[objetivo]

    if len(datos) < 10:
        raise ValueError(
            "Se requieren al menos 10 observaciones válidas."
        )

    if y.nunique() < 2:
        raise ValueError(
            "La variable objetivo debe tener al menos dos valores distintos."
        )

    numericas = X.select_dtypes(
        include=np.number
    ).columns.tolist()

    categoricas = [
        c for c in X.columns if c not in numericas
    ]

    transformadores = []

    if numericas:

        pipeline_num = Pipeline([
            ("imputacion", SimpleImputer(strategy="median")),
            ("escalado", StandardScaler())
        ])

        transformadores.append(
            ("numericas", pipeline_num, numericas)
        )

    if categoricas:

        pipeline_cat = Pipeline([
            ("imputacion", SimpleImputer(
                strategy="most_frequent"
            )),
            ("codificacion", OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            ))
        ])

        transformadores.append(
            ("categoricas", pipeline_cat, categoricas)
        )

    preprocesador = ColumnTransformer(
        transformers=transformadores,
        remainder="drop"
    )

    modelos = construir_modelos()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

    n_splits = min(5, len(X_train))

    cv = KFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=42
    )

    resultados = []
    modelos_entrenados = {}

    for nombre, modelo in modelos.items():

        pipeline = Pipeline([
            ("preprocesamiento", preprocesador),
            ("modelo", modelo)
        ])

        try:

            puntuaciones = cross_validate(
                pipeline,
                X_train,
                y_train,
                cv=cv,
                scoring={
                    "rmse": "neg_root_mean_squared_error",
                    "mae": "neg_mean_absolute_error",
                    "r2": "r2"
                },
                n_jobs=1,
                error_score="raise"
            )

            rmse_cv = -puntuaciones["test_rmse"].mean()
            mae_cv = -puntuaciones["test_mae"].mean()
            r2_cv = puntuaciones["test_r2"].mean()

            pipeline.fit(X_train, y_train)

            predicciones = pipeline.predict(X_test)

            rmse_test = np.sqrt(
                mean_squared_error(y_test, predicciones)
            )

            mae_test = mean_absolute_error(
                y_test, predicciones
            )

            r2_test = r2_score(
                y_test, predicciones
            )

            resultados.append({
                "Modelo": nombre,
                "RMSE CV": rmse_cv,
                "MAE CV": mae_cv,
                "R2 CV": r2_cv,
                "RMSE prueba": rmse_test,
                "MAE prueba": mae_test,
                "R2 prueba": r2_test
            })

            modelos_entrenados[nombre] = pipeline

        except Exception as error:

            st.warning(
                f"No fue posible entrenar {nombre}: {error}"
            )

    if not resultados:
        raise ValueError(
            "Ningún modelo pudo entrenarse. Revise las variables seleccionadas."
        )

    tabla = pd.DataFrame(resultados)

    tabla = tabla.sort_values(
        "RMSE CV",
        ascending=True
    ).reset_index(drop=True)

    mejor_nombre = tabla.iloc[0]["Modelo"]

    mejor_pipeline = modelos_entrenados[mejor_nombre]

    return (
        tabla,
        mejor_nombre,
        mejor_pipeline,
        X_test,
        y_test
    )


# ============================================================
# 6. ENCABEZADO Y NAVEGACIÓN
# ============================================================

st.markdown(
    '<div class="main-title">DataClean</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Sistema de diagnóstico, limpieza, exploración y '
    'modelamiento predictivo de datos'
    '</div>',
    unsafe_allow_html=True
)

st.divider()

paginas = [
    "Inicio",
    "Datos",
    "Diagnóstico y limpieza",
    "Exploración",
    "Modelos y predicción",
    "Informe y exportación"
]

st.sidebar.title("DATACLEAN")

for pagina in paginas:

    if st.sidebar.button(
        pagina,
        key=f"nav_{pagina}"
    ):

        st.session_state.pagina = pagina


st.sidebar.divider()

st.sidebar.caption(
    "Herramienta de análisis estadístico y preparación de datos."
)


# ============================================================
# 7. PÁGINA INICIO
# ============================================================

if st.session_state.pagina == "Inicio":

    st.markdown(
        '<div class="section-title">Panel principal</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Bienvenido a DataClean. Esta aplicación permite "
        "preparar, analizar y modelar bases de datos."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Base cargada",
            "Sí" if st.session_state.df_original is not None else "No"
        )

    with col2:
        st.metric(
            "Limpieza confirmada",
            "Sí" if st.session_state.limpieza_confirmada else "No"
        )

    with col3:
        st.metric(
            "Análisis ejecutado",
            "Sí" if st.session_state.analisis_ejecutado else "No"
        )

    st.divider()

    st.subheader("Flujo de trabajo")

    st.markdown("""
    1. **Datos:** cargar la base de datos en formato Excel o CSV.
    2. **Diagnóstico y limpieza:** identificar problemas y preparar los datos.
    3. **Selección de fuente:** elegir entre la base original y la procesada.
    4. **Exploración:** ejecutar el análisis estadístico descriptivo.
    5. **Modelos y predicción:** comparar modelos de regresión.
    6. **Informe y exportación:** descargar los resultados y el informe LaTeX.
    """)


# ============================================================
# 8. PÁGINA DATOS
# ============================================================

elif st.session_state.pagina == "Datos":

    st.markdown(
        '<div class="section-title">Carga de datos</div>',
        unsafe_allow_html=True
    )

    archivo = st.file_uploader(
        "Seleccione un archivo Excel o CSV",
        type=["csv", "xlsx", "xls"]
    )

    if archivo is not None:

        if (
            st.session_state.nombre_archivo != archivo.name
        ):

            try:

                df = cargar_archivo(archivo)

                if df.empty:
                    raise ValueError(
                        "El archivo no contiene registros."
                    )

                st.session_state.df_original = df
                st.session_state.df_limpio = None
                st.session_state.limpieza_confirmada = False
                st.session_state.analisis_ejecutado = False
                st.session_state.df_analisis = None
                st.session_state.resultados_modelos = None
                st.session_state.mejor_modelo = None
                st.session_state.modelo_entrenado = None
                st.session_state.informe_latex = None
                st.session_state.nombre_archivo = archivo.name

                st.success(
                    "Archivo cargado correctamente."
                )

            except Exception as error:

                st.error(f"Error al cargar el archivo: {error}")

    if st.session_state.df_original is not None:

        df = st.session_state.df_original

        st.subheader("Vista preliminar")

        st.dataframe(
            df.head(10),
            use_container_width=True
        )

        col1, col2, col3 = st.columns(3)

        col1.metric("Registros", df.shape[0])
        col2.metric("Variables", df.shape[1])
        col3.metric(
            "Celdas faltantes",
            int(df.isna().sum().sum())
        )

        st.subheader("Tipos de variables")

        tipos = pd.DataFrame({
            "Variable": df.columns,
            "Tipo de dato": df.dtypes.astype(str).values,
            "Valores distintos": [
                df[c].nunique() for c in df.columns
            ]
        })

        st.dataframe(
            tipos,
            use_container_width=True
        )


# ============================================================
# 9. DIAGNÓSTICO Y LIMPIEZA
# ============================================================

elif st.session_state.pagina == "Diagnóstico y limpieza":

    st.markdown(
        '<div class="section-title">Diagnóstico y limpieza</div>',
        unsafe_allow_html=True
    )

    if st.session_state.df_original is None:

        st.warning(
            "Primero debe cargar una base de datos en la sección Datos."
        )

    else:

        df = st.session_state.df_original

        st.subheader("1. Diagnóstico de calidad")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Valores faltantes",
            int(df.isna().sum().sum())
        )

        col2.metric(
            "Registros duplicados",
            int(df.duplicated().sum())
        )

        col3.metric(
            "Variables",
            df.shape[1]
        )

        st.subheader("2. Valores faltantes")

        faltantes = pd.DataFrame({
            "Variable": df.columns,
            "Faltantes": df.isna().sum().values,
            "Porcentaje (%)": (
                df.isna().mean().values * 100
            ).round(2)
        })

        st.dataframe(
            faltantes,
            use_container_width=True
        )

        st.subheader("3. Detección de valores atípicos")

        atipicos = detectar_atipicos(df)

        if not atipicos.empty:

            st.dataframe(
                atipicos,
                use_container_width=True
            )

        else:

            st.info(
                "No hay variables numéricas suficientes para aplicar IQR."
            )

        st.subheader("4. Opciones de limpieza")

        tratar_atipicos = st.checkbox(
            "Aplicar tratamiento de atípicos mediante límites IQR",
            value=True
        )

        st.info(
            "La imputación utiliza la mediana para variables "
            "numéricas y la moda para variables categóricas. "
            "Los duplicados se eliminan. El tratamiento IQR "
            "limita valores extremos; no elimina observaciones."
        )

        if st.button(
            "Aplicar limpieza y confirmar base procesada",
            type="primary"
        ):

            df_limpio = aplicar_limpieza(
                df,
                tratar_atipicos
            )

            st.session_state.df_limpio = df_limpio
            st.session_state.limpieza_confirmada = True
            st.session_state.analisis_ejecutado = False
            st.session_state.df_analisis = None
            st.session_state.resultados_modelos = None
            st.session_state.mejor_modelo = None
            st.session_state.modelo_entrenado = None

            st.success(
                "Limpieza aplicada y base procesada confirmada."
            )

        if st.session_state.limpieza_confirmada:

            st.divider()

            st.subheader("5. Comparación de resultados")

            original = st.session_state.df_original
            limpio = st.session_state.df_limpio

            col1, col2 = st.columns(2)

            with col1:

                st.markdown("**Base original**")

                st.write(
                    f"Registros: {original.shape[0]}"
                )

                st.write(
                    f"Faltantes: {original.isna().sum().sum()}"
                )

                st.write(
                    f"Duplicados: {original.duplicated().sum()}"
                )

            with col2:

                st.markdown("**Base procesada**")

                st.write(
                    f"Registros: {limpio.shape[0]}"
                )

                st.write(
                    f"Faltantes: {limpio.isna().sum().sum()}"
                )

                st.write(
                    f"Duplicados: {limpio.duplicated().sum()}"
                )

            st.dataframe(
                limpio.head(10),
                use_container_width=True
            )

            st.download_button(
                "Descargar base procesada en Excel",
                data=bytes_excel(limpio),
                file_name="DataClean_base_procesada.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            )

            st.download_button(
                "Descargar base procesada en CSV",
                data=bytes_csv(limpio),
                file_name="DataClean_base_procesada.csv",
                mime="text/csv"
            )


# ============================================================
# 10. SELECCIÓN DE FUENTE Y EXPLORACIÓN
# ============================================================

elif st.session_state.pagina == "Exploración":

    st.markdown(
        '<div class="section-title">Exploración estadística</div>',
        unsafe_allow_html=True
    )

    if st.session_state.df_original is None:

        st.warning("Primero debe cargar una base de datos.")

    elif not st.session_state.limpieza_confirmada:

        st.warning(
            "Antes de ejecutar los análisis debe realizar y "
            "confirmar el proceso de limpieza en Diagnóstico y limpieza."
        )

    else:

        st.subheader("1. Seleccionar base de datos")

        fuente = st.radio(
            "¿Con qué base desea trabajar?",
            ["Original", "Procesada"],
            horizontal=True,
            key="selector_fuente"
        )

        if fuente != st.session_state.fuente:

            st.session_state.fuente = fuente
            st.session_state.analisis_ejecutado = False
            st.session_state.df_analisis = None
            st.session_state.resultados_modelos = None
            st.session_state.mejor_modelo = None
            st.session_state.modelo_entrenado = None

        df = obtener_fuente()

        st.info(
            f"Fuente seleccionada: **Base {fuente}**"
        )

        st.subheader("2. Ejecutar análisis")

        if st.button(
            "Ejecutar análisis estadístico",
            type="primary"
        ):

            st.session_state.df_analisis = df.copy()
            st.session_state.analisis_ejecutado = True
            st.session_state.resultados_modelos = None
            st.session_state.mejor_modelo = None
            st.session_state.modelo_entrenado = None

            st.success(
                f"Análisis ejecutado utilizando la base {fuente}."
            )

        if st.session_state.analisis_ejecutado:

            df = st.session_state.df_analisis

            st.divider()

            st.subheader("3. Resumen estadístico")

            st.dataframe(
                df.describe(include="all").T,
                use_container_width=True
            )

            st.subheader("4. Distribución de variables")

            numericas = df.select_dtypes(
                include=np.number
            ).columns.tolist()

            if numericas:

                variable = st.selectbox(
                    "Seleccione una variable numérica",
                    numericas
                )

                fig, ax = plt.subplots(figsize=(9, 4))

                sns.histplot(
                    df[variable].dropna(),
                    kde=True,
                    ax=ax
                )

                ax.set_title(
                    f"Distribución de {variable}"
                )

                st.pyplot(fig)
                plt.close(fig)

                fig, ax = plt.subplots(figsize=(9, 3))

                sns.boxplot(
                    x=df[variable],
                    ax=ax
                )

                ax.set_title(
                    f"Diagrama de caja de {variable}"
                )

                st.pyplot(fig)
                plt.close(fig)

            else:

                st.info(
                    "No se identificaron variables numéricas."
                )

            st.subheader("5. Matriz de correlaciones")

            if len(numericas) >= 2:

                correlaciones = df[numericas].corr()

                fig, ax = plt.subplots(figsize=(10, 6))

                sns.heatmap(
                    correlaciones,
                    annot=True,
                    cmap="coolwarm",
                    fmt=".2f",
                    ax=ax
                )

                st.pyplot(fig)
                plt.close(fig)

                st.dataframe(
                    correlaciones,
                    use_container_width=True
                )

            else:

                st.info(
                    "Se requieren al menos dos variables numéricas."
                )


# ============================================================
# 11. MODELOS Y PREDICCIÓN
# ============================================================

elif st.session_state.pagina == "Modelos y predicción":

    st.markdown(
        '<div class="section-title">Modelos y predicción</div>',
        unsafe_allow_html=True
    )

    if not st.session_state.analisis_ejecutado:

        st.warning(
            "Primero debe confirmar la limpieza, seleccionar "
            "la fuente y ejecutar el análisis en Exploración."
        )

    else:

        df = st.session_state.df_analisis.copy()

        st.write(
            f"Base utilizada: **{st.session_state.fuente}**"
        )

        st.info(
            "Este módulo está diseñado para predecir una variable "
            "numérica, por ejemplo, el rendimiento académico."
        )

        numericas = df.select_dtypes(
            include=np.number
        ).columns.tolist()

        if len(numericas) < 2:

            st.warning(
                "Se necesitan al menos dos variables numéricas."
            )

        else:

            st.subheader("1. Configuración del modelo")

            objetivo = st.selectbox(
                "Seleccione la variable objetivo (Y)",
                numericas
            )

            posibles_predictores = [
                c for c in df.columns if c != objetivo
            ]

            predictores = st.multiselect(
                "Seleccione las variables predictoras (X)",
                posibles_predictores,
                default=[
                    c for c in posibles_predictores
                    if c in numericas
                ]
            )

            st.caption(
                "Excluya identificadores, códigos y variables "
                "que revelen directamente el resultado que desea predecir."
            )

            if st.button(
                "Entrenar y comparar modelos",
                type="primary"
            ):

                if not predictores:

                    st.error(
                        "Debe seleccionar al menos una variable predictora."
                    )

                else:

                    try:

                        with st.spinner(
                            "Entrenando y comparando modelos..."
                        ):

                            (
                                tabla,
                                mejor_nombre,
                                mejor_pipeline,
                                X_test,
                                y_test
                            ) = entrenar_modelos(
                                df,
                                objetivo,
                                predictores
                            )

                        st.session_state.resultados_modelos = tabla
                        st.session_state.mejor_modelo = mejor_nombre
                        st.session_state.modelo_entrenado = mejor_pipeline
                        st.session_state.columnas_modelo = predictores
                        st.session_state.objetivo_modelo = objetivo
                        st.session_state.X_test = X_test
                        st.session_state.y_test = y_test

                        st.success(
                            "Comparación de modelos completada."
                        )

                    except Exception as error:

                        st.error(
                            f"Error durante el entrenamiento: {error}"
                        )

            if st.session_state.resultados_modelos is not None:

                st.divider()

                st.subheader("2. Comparación de modelos")

                resultados = st.session_state.resultados_modelos

                st.dataframe(
                    resultados.round(4),
                    use_container_width=True
                )

                st.subheader("3. Mejor modelo")

                st.success(
                    f"Modelo seleccionado por RMSE de validación cruzada: "
                    f"{st.session_state.mejor_modelo}"
                )

                st.write(
                    "La selección se realiza utilizando el menor RMSE "
                    "promedio de validación cruzada."
                )

                st.subheader("4. Importancia de variables")

                try:

                    modelo = st.session_state.modelo_entrenado

                    X_test = st.session_state.X_test
                    y_test = st.session_state.y_test

                    importancia = permutation_importance(
                        modelo,
                        X_test,
                        y_test,
                        n_repeats=10,
                        random_state=42,
                        scoring="r2"
                    )

                    tabla_importancia = pd.DataFrame({
                        "Variable": X_test.columns,
                        "Importancia": importancia.importances_mean
                    }).sort_values(
                        "Importancia",
                        ascending=False
                    )

                    st.dataframe(
                        tabla_importancia.round(4),
                        use_container_width=True
                    )

                    fig, ax = plt.subplots(figsize=(9, 4))

                    sns.barplot(
                        data=tabla_importancia,
                        x="Importancia",
                        y="Variable",
                        ax=ax
                    )

                    ax.set_title(
                        "Importancia predictiva de variables"
                    )

                    st.pyplot(fig)
                    plt.close(fig)

                except Exception as error:

                    st.warning(
                        f"No se pudo calcular la importancia: {error}"
                    )

                st.subheader("5. Predicción para un nuevo estudiante")

                st.write(
                    "Introduzca los valores de las variables "
                    "predictoras para obtener una estimación."
                )

                datos_nuevos = {}

                columnas = st.session_state.columnas_modelo

                for columna in columnas:

                    if pd.api.types.is_numeric_dtype(df[columna]):

                        valor = float(
                            df[columna].median()
                        )

                        datos_nuevos[columna] = st.number_input(
                            columna,
                            value=valor,
                            key=f"pred_{columna}"
                        )

                    else:

                        opciones = (
                            df[columna]
                            .dropna()
                            .astype(str)
                            .unique()
                            .tolist()
                        )

                        if opciones:

                            datos_nuevos[columna] = st.selectbox(
                                columna,
                                opciones,
                                key=f"pred_{columna}"
                            )

                        else:

                            datos_nuevos[columna] = st.text_input(
                                columna,
                                key=f"pred_{columna}"
                            )

                if st.button(
                    "Predecir rendimiento académico",
                    type="primary"
                ):

                    nuevo = pd.DataFrame([datos_nuevos])

                    try:

                        prediccion = (
                            st.session_state.modelo_entrenado
                            .predict(nuevo)[0]
                        )

                        st.metric(
                            "Rendimiento académico estimado",
                            f"{prediccion:.3f}"
                        )

                        st.caption(
                            "La predicción es una estimación estadística, "
                            "no una calificación garantizada. Su precisión "
                            "depende de la calidad y representatividad "
                            "de los datos utilizados."
                        )

                    except Exception as error:

                        st.error(
                            f"No se pudo generar la predicción: {error}"
                        )


# ============================================================
# 12. INFORME Y EXPORTACIÓN
# ============================================================

elif st.session_state.pagina == "Informe y exportación":

    st.markdown(
        '<div class="section-title">Informe y exportación</div>',
        unsafe_allow_html=True
    )

    if st.session_state.df_original is None:

        st.warning(
            "Primero debe cargar una base de datos."
        )

    else:

        st.subheader("1. Selección de base para exportar")

        opciones = ["Original"]

        if st.session_state.limpieza_confirmada:
            opciones.append("Procesada")

        fuente_exportacion = st.radio(
            "Seleccione la base de datos",
            opciones,
            horizontal=True
        )

        if fuente_exportacion == "Original":

            df = st.session_state.df_original

        else:

            df = st.session_state.df_limpio

        st.write(
            f"Fuente seleccionada: **{fuente_exportacion}**"
        )

        st.subheader("2. Exportación de datos")

        col1, col2 = st.columns(2)

        with col1:

            st.download_button(
                "Descargar archivo Excel",
                data=bytes_excel(df),
                file_name=f"DataClean_{fuente_exportacion}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            )

        with col2:

            st.download_button(
                "Descargar archivo CSV",
                data=bytes_csv(df),
                file_name=f"DataClean_{fuente_exportacion}.csv",
                mime="text/csv"
            )

        st.divider()

        st.subheader("3. Generación del informe LaTeX")

        resultados = st.session_state.resultados_modelos

        if st.button(
            "Generar código LaTeX del informe",
            type="primary"
        ):

            st.session_state.informe_latex = generar_informe(
                df,
                fuente_exportacion,
                resultados
            )

            st.success(
                "Informe LaTeX generado correctamente."
            )

        if st.session_state.informe_latex is not None:

            st.download_button(
                "Descargar informe LaTeX (.tex)",
                data=st.session_state.informe_latex.encode("utf-8"),
                file_name="Informe_DataClean.tex",
                mime="text/plain"
            )

            with st.expander(
                "Visualizar código LaTeX"
            ):

                st.code(
                    st.session_state.informe_latex,
                    language="latex"
                )

            st.info(
                "El archivo .tex puede abrirse y compilarse "
                "en Overleaf o TeXstudio. Las tablas se generan "
                "a partir de los datos seleccionados."
            )

        st.divider()

        st.subheader("4. Resumen del proyecto")

        st.write(
            f"Registros: {df.shape[0]}"
        )

        st.write(
            f"Variables: {df.shape[1]}"
        )

        st.write(
            f"Fuente: {fuente_exportacion}"
        )

        if resultados is not None:

            st.write(
                f"Modelos entrenados: {len(resultados)}"
            )

            st.write(
                f"Mejor modelo: {st.session_state.mejor_modelo}"
            )


# ============================================================
# 13. PIE DE PÁGINA
# ============================================================

st.divider()

st.caption(
    "DataClean | Herramienta de diagnóstico, limpieza, "
    "exploración y modelamiento estadístico."
)
