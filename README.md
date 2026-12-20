# DataClean

Plataforma académica de análisis estadístico desarrollada con Python y Streamlit.

## Funcionalidades
- Importación de archivos CSV y Excel.
- Perfilado y limpieza básica de datos.
- Análisis exploratorio: estadísticos, frecuencias y gráficos.
- Pruebas de hipótesis: Shapiro-Wilk, t de Student independiente y Pearson.
- Regresión lineal mediante mínimos cuadrados ordinarios (OLS).
- Exportación de datos y resumen a Excel.

## Ejecución local
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Google Colab
Abrir `notebooks/DataClean_Colab.ipynb` en Google Colab y ejecutar las celdas en orden.

## Nota metodológica
Las pruebas disponibles son herramientas iniciales. La selección de una prueba debe justificarse según la pregunta de investigación, escala de medición, diseño, independencia de observaciones y supuestos estadísticos. Un resultado de normalidad no determina por sí solo toda la estrategia inferencial.
