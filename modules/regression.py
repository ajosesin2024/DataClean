import statsmodels.api as sm
from scipy import stats

def fit_ols(df, y_col, x_cols):
    data = df[[y_col] + x_cols].dropna()
    if len(data) <= len(x_cols) + 1:
        raise ValueError("No hay suficientes observaciones completas para estimar el modelo.")
    X = sm.add_constant(data[x_cols], has_constant="add")
    model = sm.OLS(data[y_col], X).fit()
    residuals = model.resid
    shapiro_p = None
    if 3 <= len(residuals) <= 5000:
        shapiro_p = float(stats.shapiro(residuals).pvalue)
    diagnostics = {
        "n": int(model.nobs),
        "R2": float(model.rsquared),
        "R2_ajustado": float(model.rsquared_adj),
        "F": float(model.fvalue) if model.fvalue is not None else None,
        "p_modelo": float(model.f_pvalue) if model.f_pvalue is not None else None,
        "Durbin_Watson": float(sm.stats.stattools.durbin_watson(residuals)),
        "p_Shapiro_residuos": shapiro_p
    }
    return model, model.summary().as_text(), diagnostics
