from io import BytesIO
import pandas as pd

def dataframe_to_excel(df):
    output = BytesIO()
    with pd.ExcelWriter(output, engine="xlsxwriter") as writer:
        df.to_excel(writer, sheet_name="Datos", index=False)
        df.describe(include="all").transpose().to_excel(writer, sheet_name="Resumen")
    output.seek(0)
    return output.getvalue()
