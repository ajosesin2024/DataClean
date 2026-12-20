import matplotlib.pyplot as plt
import seaborn as sns

def numeric_histogram(df, column):
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.histplot(data=df, x=column, kde=True, ax=ax)
    ax.set_title(f"Distribución de {column}")
    ax.set_xlabel(column)
    ax.set_ylabel("Frecuencia")
    fig.tight_layout()
    return fig

def correlation_heatmap(df):
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm",
                center=0, fmt=".2f", ax=ax)
    ax.set_title("Matriz de correlaciones")
    fig.tight_layout()
    return fig
