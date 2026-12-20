import numpy as np
from scipy import stats

def run_shapiro(series, alpha=0.05):
    values = series.dropna()
    if len(values) < 3:
        raise ValueError("Shapiro-Wilk requiere al menos 3 observaciones.")
    if len(values) > 5000:
        values = values.sample(5000, random_state=123)
    statistic, pvalue = stats.shapiro(values)
    return {
        "prueba": "Shapiro-Wilk",
        "H0": "Los datos proceden de una distribución normal.",
        "H1": "Los datos no proceden de una distribución normal.",
        "n": int(len(values)), "estadistico": float(statistic),
        "p_valor": float(pvalue), "alfa": float(alpha),
        "decision": "Rechazar H0" if pvalue < alpha else "No rechazar H0"
    }

def run_independent_ttest(df, value_col, group_col, alpha=0.05):
    data = df[[value_col, group_col]].dropna()
    groups = list(data[group_col].unique())
    if len(groups) != 2:
        raise ValueError("La variable de agrupación debe tener exactamente dos grupos.")
    a = data.loc[data[group_col] == groups[0], value_col]
    b = data.loc[data[group_col] == groups[1], value_col]
    levene_stat, levene_p = stats.levene(a, b)
    equal_var = levene_p >= alpha
    statistic, pvalue = stats.ttest_ind(a, b, equal_var=equal_var)
    return {
        "prueba": "t de Student para muestras independientes",
        "grupos": [str(groups[0]), str(groups[1])],
        "media_grupo_1": float(a.mean()), "media_grupo_2": float(b.mean()),
        "levene_p": float(levene_p), "varianzas_iguales_asumidas": bool(equal_var),
        "estadistico_t": float(statistic), "p_valor": float(pvalue),
        "alfa": float(alpha),
        "decision": "Rechazar H0" if pvalue < alpha else "No rechazar H0"
    }

def run_pearson(df, x_col, y_col, alpha=0.05):
    data = df[[x_col, y_col]].dropna()
    if len(data) < 3:
        raise ValueError("Se requieren al menos 3 pares de observaciones.")
    r, pvalue = stats.pearsonr(data[x_col], data[y_col])
    return {
        "prueba": "Correlación de Pearson",
        "H0": "La correlación lineal poblacional es igual a cero.",
        "H1": "La correlación lineal poblacional es distinta de cero.",
        "n": int(len(data)), "r": float(r), "p_valor": float(pvalue),
        "alfa": float(alpha),
        "decision": "Rechazar H0" if pvalue < alpha else "No rechazar H0"
    }
