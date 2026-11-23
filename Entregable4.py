

# 1. IMPORTAR LIBRERÍAS


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")


# 2. CARGAR DATASET


df = pd.read_csv(
    "../data/raw/steam-200k.csv",
    header=None
)

# Asignar nombres a las columnas
df.columns = [
    "user_id",
    "game",
    "behavior",
    "value",
    "extra"
]


# 3. EXPLORACIÓN INICIAL


print("Dimensiones:", df.shape)

display(df.head())

print("\nTipos de datos:")
print(df.dtypes)

print("\nInformación general:")
df.info()

print("\nValores nulos:")
print(df.isnull().sum())

print("\nRegistros duplicados:")
print(df.duplicated().sum())

print("\nEstadísticas descriptivas:")
display(df.describe(include="all"))

print("\nComportamientos registrados:")
print(df["behavior"].value_counts())

print("\nCantidad de usuarios:")
print(df["user_id"].nunique())

print("\nCantidad de videojuegos:")
print(df["game"].nunique())


# 4. EXPLORAR COLUMNA EXTRA


print("Valores de la columna extra:")
print(df["extra"].value_counts(dropna=False))


#----------------------------------------------------------------------------------------------------------

# DISTRIBUCIÓN DE COMPORTAMIENTOS


plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="behavior"
)

plt.title("Distribución de comportamientos de Steam")
plt.xlabel("Tipo de comportamiento")
plt.ylabel("Cantidad de registros")
plt.tight_layout()
plt.show()


#----------------------------------------------------------------------------------------------------------


# DISTRIBUCIÓN DE HORAS JUGADAS


play_data = df[df["behavior"] == "play"]

plt.figure(figsize=(9, 5))

sns.histplot(
    data=play_data,
    x="value",
    bins=50
)

plt.title("Distribución de horas jugadas")
plt.xlabel("Horas jugadas")
plt.ylabel("Frecuencia")
plt.tight_layout()
plt.show()


#----------------------------------------------------------------------------------------------------------


# VIDEOJUEGOS MÁS POPULARES


top_games = (
    df[df["behavior"] == "purchase"]
    .groupby("game")["user_id"]
    .count()
    .sort_values(ascending=False)
    .head(10)
)

plt.figure(figsize=(10, 6))

top_games.sort_values().plot(kind="barh")

plt.title("Top 10 videojuegos más comprados")
plt.xlabel("Cantidad de compras registradas")
plt.ylabel("Videojuego")
plt.tight_layout()
plt.show()


#----------------------------------------------------------------------------------------------------------


# 1. LIMPIEZA

df = df.drop(columns=["extra"])


df = df.drop_duplicates().copy()


df["user_id"] = df["user_id"].astype(str)

df["game"] = df["game"].astype(str).str.strip()

df["behavior"] = df["behavior"].astype(str).str.lower().str.strip()

df["value"] = pd.to_numeric(
    df["value"], errors="coerce"
)


df = df.dropna(
    subset=["user_id", "game", "behavior", "value"]
)

df = df[
    df["behavior"].isin(["purchase", "play"])
].copy()

df = df[df["value"] >= 0].copy()


purchases = df[df["behavior"] == "purchase"]

plays = df[df["behavior"] == "play"]


# 2. AGRUPAR COMPRAS POR USUARIO


user_purchases = (
    purchases.groupby("user_id")
    .agg(
        total_purchases=("game", "nunique")
    )
)


# 3. AGRUPAR HORAS JUGADAS


user_plays = (
    plays.groupby("user_id")
    .agg(
        total_hours=("value", "sum"),
        games_played=("game", "nunique")
    )
)


# 4. UNIFICAR INFORMACIÓN


user_data = user_purchases.join(
    user_plays,
    how="outer"
).fillna(0)


# 5. CREAR VARIABLES NUEVAS


user_data["games_not_played"] = (
    user_data["total_purchases"] -
    user_data["games_played"]
).clip(lower=0)

user_data["avg_hours_per_game"] = np.where(
    user_data["games_played"] > 0,
    user_data["total_hours"] /
    user_data["games_played"],
    0
)

user_data["play_purchase_ratio"] = np.where(
    user_data["total_purchases"] > 0,
    user_data["games_played"] /
    user_data["total_purchases"],
    0
)

display(user_data.head())

print("Dimensiones de la tabla de usuarios:")
print(user_data.shape)


#----------------------------------------------------------------------------------------------------------


from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

# Variables seleccionadas
features = [
    "total_purchases",
    "total_hours",
    "games_played",
    "games_not_played",
    "avg_hours_per_game",
    "play_purchase_ratio"
]

X = user_data[features].copy()


X_log = np.log1p(X)


scaler = StandardScaler()

X_scaled = scaler.fit_transform(X_log)

print("Datos preparados para clustering.")
print("Dimensiones:", X_scaled.shape)


#----------------------------------------------------------------------------------------------------------



# MÉTODO DEL CODO


inertias = []

k_values = range(2, 10)

for k in k_values:

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    model.fit(X_scaled)

    inertias.append(model.inertia_)

plt.figure(figsize=(9, 5))

plt.plot(
    k_values,
    inertias,
    marker="o"
)

plt.title("Método del codo - Selección de clusters")
plt.xlabel("Número de clusters (K)")
plt.ylabel("Inercia")
plt.xticks(list(k_values))
plt.tight_layout()
plt.show()



#----------------------------------------------------------------------------------------------------------


# EVALUACIÓN DE CLUSTERS


silhouette_scores = []

for k in range(2, 9):

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(X_scaled)

    score = silhouette_score(
        X_scaled,
        labels,
        sample_size=min(3000, len(X_scaled)),
        random_state=42
    )

    silhouette_scores.append(score)

    print(f"K = {k} | Silhouette Score = {score:.4f}")

plt.figure(figsize=(9, 5))

plt.plot(
    range(2, 9),
    silhouette_scores,
    marker="o"
)

plt.title("Evaluación de modelos - Silhouette Score")
plt.xlabel("Número de clusters")
plt.ylabel("Silhouette Score")
plt.tight_layout()
plt.show()



#----------------------------------------------------------------------------------------------------------


# MODELO K-MEANS


optimal_k = 4 

kmeans = KMeans(
    n_clusters=optimal_k,
    random_state=42,
    n_init=10
)

user_data["Cluster"] = kmeans.fit_predict(
    X_scaled
)

print("Modelo entrenado correctamente.")

print("\nCantidad de usuarios por cluster:")

print(
    user_data["Cluster"].value_counts().sort_index()
)



#----------------------------------------------------------------------------------------------------------


# REDUCCIÓN DE DIMENSIONALIDAD


pca = PCA(n_components=2)

X_pca = pca.fit_transform(X_scaled)

pca_df = pd.DataFrame(
    X_pca,
    columns=["Componente 1", "Componente 2"],
    index=user_data.index
)

pca_df["Cluster"] = user_data["Cluster"].values

plt.figure(figsize=(10, 7))

sns.scatterplot(
    data=pca_df,
    x="Componente 1",
    y="Componente 2",
    hue="Cluster",
    palette="viridis",
    alpha=0.6
)

plt.title("Segmentación de usuarios de Steam mediante K-Means")
plt.xlabel("Componente principal 1")
plt.ylabel("Componente principal 2")
plt.legend(title="Cluster")
plt.tight_layout()
plt.show()

print(
    "Varianza explicada por PCA:",
    pca.explained_variance_ratio_.sum()
)


#----------------------------------------------------------------------------------------------------------



# COMPARACIÓN DE CLUSTERS


profile_plot = cluster_profile[features].T

profile_plot.plot(
    kind="bar",
    figsize=(12, 6)
)

plt.title("Comparación de características por cluster")
plt.xlabel("Variables de comportamiento")
plt.ylabel("Valor promedio")
plt.xticks(rotation=35, ha="right")
plt.legend(title="Cluster")
plt.tight_layout()
plt.show()
