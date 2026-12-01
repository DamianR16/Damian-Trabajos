

# PROYECTO FINAL DE MACHINE LEARNING
# SEGMENTACION DE USUARIOS DE STEAM
# Autor: [DAMIAN]


# 1. IMPORTAR LIBRERIAS

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import RobustScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")

# ============================================================
# 2. CONFIGURACION DEL PROYECTO
# ============================================================

RUTA_DATOS = "data/steam-200k.csv"
CARPETA_RESULTADOS = "resultados"
os.makedirs(CARPETA_RESULTADOS, exist_ok=True)

os.makedirs(
    f"{CARPETA_RESULTADOS}/graficas",
    exist_ok=True
)

os.makedirs(
    f"{CARPETA_RESULTADOS}/tablas",
    exist_ok=True
)


# ============================================================
# 3. OBTENCION Y COMPRENSION DE LOS DATOS
# ============================================================

def cargar_datos():

    print("\n====================================")
    print("1. CARGA DEL DATASET")
    print("====================================")

    if not os.path.exists(RUTA_DATOS):
        raise FileNotFoundError(
            "No se encuentra el archivo steam-200k.csv. "
            "Comprueba que esté dentro de la carpeta data."
        )

    # El dataset original puede tener cuatro o cinco columnas.
    datos = pd.read_csv(RUTA_DATOS, header=None)

    if datos.shape[1] == 5:
        datos = datos.iloc[:, :4]

    elif datos.shape[1] != 4:
        raise ValueError(
            f"Se esperaban 4 o 5 columnas y se encontraron "
            f"{datos.shape[1]}."
        )

    datos.columns = [
        "user_id",
        "game",
        "behavior",
        "value"
    ]

    # Convertir variables a sus tipos correspondientes.
    datos["user_id"] = pd.to_numeric(
        datos["user_id"], errors="coerce"
    )

    datos["game"] = datos["game"].astype("string").str.strip()

    datos["behavior"] = (
        datos["behavior"]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    datos["value"] = pd.to_numeric(
        datos["value"], errors="coerce"
    )

    print("Dataset cargado correctamente.")
    print("Dimensiones:", datos.shape)

    print("\nPrimeros registros:")
    print(datos.head())

    print("\nInformación del dataset:")
    datos.info()

    print("\nTipos de datos:")
    print(datos.dtypes)

    print("\nValores nulos:")
    print(datos.isnull().sum())

    print("\nRegistros duplicados:")
    print(datos.duplicated().sum())

    print("\nEstadísticas descriptivas:")
    print(datos.describe(include="all"))

    print("\nComportamientos registrados:")
    print(datos["behavior"].value_counts())

    print("\nUsuarios únicos:", datos["user_id"].nunique())
    print("Videojuegos únicos:", datos["game"].nunique())

    return datos


# ============================================================
# 4. ANALISIS EXPLORATORIO DE DATOS (EDA)
# ============================================================

def analisis_exploratorio(datos):

    print("\n====================================")
    print("2. ANALISIS EXPLORATORIO")
    print("====================================")

    # Frecuencia de compras y horas de juego.
    plt.figure(figsize=(8, 5))

    sns.countplot(
        data=datos,
        x="behavior",
        order=datos["behavior"].value_counts().index
    )

    plt.title("Distribución de comportamientos de Steam")
    plt.xlabel("Tipo de comportamiento")
    plt.ylabel("Cantidad de registros")
    plt.tight_layout()

    plt.savefig(
        f"{CARPETA_RESULTADOS}/graficas/01_comportamientos.png"
    )

    plt.show()
    plt.close()

    # Distribución de horas de juego.
    horas = datos.loc[
        datos["behavior"] == "play", "value"
    ].dropna()

    if not horas.empty:

        limite = horas.quantile(0.99)

        plt.figure(figsize=(9, 5))

        sns.histplot(
            horas.clip(upper=limite),
            bins=40,
            kde=True
        )

        plt.title("Distribución de horas de juego")
        plt.xlabel("Horas registradas")
        plt.ylabel("Frecuencia")
        plt.tight_layout()

        plt.savefig(
            f"{CARPETA_RESULTADOS}/graficas/02_horas_juego.png"
        )

        plt.show()
        plt.close()

    # Videojuegos con más usuarios.
    juegos_populares = (
        datos[datos["behavior"] == "play"]
        .groupby("game")["user_id"]
        .nunique()
        .sort_values(ascending=False)
        .head(15)
    )

    plt.figure(figsize=(10, 7))

    sns.barplot(
        x=juegos_populares.values,
        y=juegos_populares.index
    )

    plt.title("15 videojuegos con más usuarios")
    plt.xlabel("Cantidad de usuarios")
    plt.ylabel("Videojuego")
    plt.tight_layout()

    plt.savefig(
        f"{CARPETA_RESULTADOS}/graficas/03_juegos_populares.png"
    )

    plt.show()
    plt.close()

    print("Análisis exploratorio terminado.")


# ============================================================
# 5. LIMPIEZA Y PREPARACION DE LOS DATOS
# ============================================================

def preparar_datos(datos):

    print("\n====================================")
    print("3. PREPARACION DE LOS DATOS")
    print("====================================")

    datos = datos.dropna(
        subset=["user_id", "game", "behavior", "value"]
    ).copy()

    # Mantener únicamente compras y registros de juego.
    datos = datos[
        datos["behavior"].isin(["purchase", "play"])
    ]

    # Eliminar valores negativos.
    datos = datos[datos["value"] >= 0]

    # Eliminar duplicados exactos.
    datos = datos.drop_duplicates()

    # Separar compras y juegos utilizados.
    compras = datos[
        datos["behavior"] == "purchase"
    ]

    juegos = datos[
        datos["behavior"] == "play"
    ]

    # Características de compras.
    compras_usuario = (
        compras.groupby("user_id")
        .agg(
            total_purchases=("game", "nunique")
        )
    )

    # Características de actividad.
    juegos_usuario = (
        juegos.groupby("user_id")
        .agg(
            total_hours=("value", "sum"),
            games_played=("game", "nunique"),
            avg_hours_per_game=("value", "mean"),
            median_hours_per_game=("value", "median"),
            max_hours_single_game=("value", "max")
        )
    )

    # Unir información por usuario.
    usuarios = compras_usuario.join(
        juegos_usuario,
        how="outer"
    ).fillna(0)

    # Ingeniería de características.
    usuarios["games_not_played"] = (
        usuarios["total_purchases"]
        - usuarios["games_played"]
    ).clip(lower=0)

    usuarios["play_purchase_ratio"] = (
        usuarios["games_played"]
        / usuarios["total_purchases"].replace(0, np.nan)
    ).fillna(0).clip(upper=1)

    usuarios = usuarios.replace(
        [np.inf, -np.inf], np.nan
    ).fillna(0)

    usuarios = usuarios[
        usuarios.sum(axis=1) > 0
    ]

    usuarios.index.name = "user_id"

    usuarios.to_csv(
        f"{CARPETA_RESULTADOS}/tablas/usuarios_preparados.csv"
    )

    print("Preparación terminada.")
    print("Usuarios analizados:", usuarios.shape[0])

    print("\nCaracterísticas creadas:")
    print(usuarios.head())

    return usuarios


# ============================================================
# 6. DETECCION DE VALORES ATIPICOS
# ============================================================

def detectar_atipicos(usuarios):

    print("\n====================================")
    print("4. DETECCION DE VALORES ATIPICOS")
    print("====================================")

    resultados = []

    for columna in usuarios.columns:

        Q1 = usuarios[columna].quantile(0.25)
        Q3 = usuarios[columna].quantile(0.75)

        IQR = Q3 - Q1

        limite_inferior = Q1 - 1.5 * IQR
        limite_superior = Q3 + 1.5 * IQR

        atipicos = usuarios[
            (usuarios[columna] < limite_inferior)
            |
            (usuarios[columna] > limite_superior)
        ]

        resultados.append({
            "variable": columna,
            "limite_inferior": limite_inferior,
            "limite_superior": limite_superior,
            "cantidad_atipicos": len(atipicos)
        })

        print(
            columna,
            "-> valores atípicos:",
            len(atipicos)
        )

    tabla = pd.DataFrame(resultados)

    tabla.to_csv(
        f"{CARPETA_RESULTADOS}/tablas/valores_atipicos.csv",
        index=False
    )

    # No eliminamos automáticamente los valores atípicos.
    print(
        "Los valores atípicos se identifican, "
        "pero se conservan para no perder usuarios intensivos."
    )


# ============================================================
# 7. ESCALAMIENTO DE VARIABLES
# ============================================================

def escalar_datos(usuarios):

    print("\n====================================")
    print("5. ESCALAMIENTO")
    print("====================================")

    # Reducir asimetría de las variables.
    datos_log = np.log1p(
        usuarios.clip(lower=0)
    )

    # Escalamiento robusto.
    escalador = RobustScaler()

    X = escalador.fit_transform(datos_log)

    print("Datos escalados correctamente.")
    print("Dimensiones:", X.shape)

    return X


# ============================================================
# 8. MODELO K-MEANS
# ============================================================

def modelo_kmeans(X):

    print("\n====================================")
    print("6. MODELO K-MEANS")
    print("====================================")

    resultados = []

    max_k = min(8, len(X) - 1)

    for k in range(2, max_k + 1):

        modelo = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

        etiquetas = modelo.fit_predict(X)

        silhouette = silhouette_score(
            X,
            etiquetas,
            sample_size=min(5000, len(X)),
            random_state=42
        )

        resultados.append({
            "k": k,
            "inertia": modelo.inertia_,
            "silhouette": silhouette
        })

        print(
            f"K={k} | "
            f"Inertia={modelo.inertia_:.2f} | "
            f"Silhouette={silhouette:.4f}"
        )

    tabla = pd.DataFrame(resultados)

    tabla.to_csv(
        f"{CARPETA_RESULTADOS}/tablas/comparacion_k.csv",
        index=False
    )

    # Gráfica del método del codo.
    plt.figure(figsize=(8, 5))

    plt.plot(
        tabla["k"],
        tabla["inertia"],
        marker="o"
    )

    plt.title("Método del codo - K-Means")
    plt.xlabel("Cantidad de clusters")
    plt.ylabel("Inercia")
    plt.tight_layout()

    plt.savefig(
        f"{CARPETA_RESULTADOS}/graficas/04_metodo_codo.png"
    )

    plt.show()
    plt.close()

    # Seleccionar K con mayor Silhouette.
    mejor_k = int(
        tabla.loc[
            tabla["silhouette"].idxmax(),
            "k"
        ]
    )

    print("\nMejor cantidad de clusters:", mejor_k)

    modelo_final = KMeans(
        n_clusters=mejor_k,
        random_state=42,
        n_init=10
    )

    etiquetas = modelo_final.fit_predict(X)

    return modelo_final, etiquetas, mejor_k


# ============================================================
# 9. MODELO DE CLUSTERING JERARQUICO
# ============================================================

def modelo_jerarquico(X, k, indices_muestra):

    print("\n====================================")
    print("7. CLUSTERING JERARQUICO")
    print("====================================")

    # Se entrena sobre la misma muestra para permitir
    # comparar ambos modelos sin un coste cuadrático excesivo.
    X_muestra = X[indices_muestra]

    modelo = AgglomerativeClustering(
        n_clusters=k,
        linkage="ward"
    )

    etiquetas = modelo.fit_predict(X_muestra)

    print("Modelo jerárquico entrenado.")
    print("Usuarios en la muestra:", len(X_muestra))

    return modelo, etiquetas


# ============================================================
# 10. EVALUACION DE LOS MODELOS
# ============================================================

def evaluar_modelos(X, etiquetas_kmeans,
                    indices_muestra, etiquetas_jerarquico):

    print("\n====================================")
    print("8. EVALUACION DE MODELOS")
    print("====================================")

    X_muestra = X[indices_muestra]
    etiquetas_kmeans_muestra = etiquetas_kmeans[indices_muestra]

    modelos = {
        "K-Means": (
            X_muestra,
            etiquetas_kmeans_muestra
        ),
        "Clustering Jerarquico": (
            X_muestra,
            etiquetas_jerarquico
        )
    }

    resultados = []

    for nombre, (datos, etiquetas) in modelos.items():

        resultado = {
            "modelo": nombre,
            "silhouette": silhouette_score(
                datos, etiquetas
            ),
            "davies_bouldin": davies_bouldin_score(
                datos, etiquetas
            ),
            "calinski_harabasz": calinski_harabasz_score(
                datos, etiquetas
            )
        }

        resultados.append(resultado)

        print("\n", nombre)
        print("Silhouette:", round(resultado["silhouette"], 4))
        print("Davies-Bouldin:", round(resultado["davies_bouldin"], 4))
        print("Calinski-Harabasz:", round(resultado["calinski_harabasz"], 2))

    tabla = pd.DataFrame(resultados)

    tabla.to_csv(
        f"{CARPETA_RESULTADOS}/tablas/evaluacion_modelos.csv",
        index=False
    )

    return tabla


# ============================================================
# 11. VISUALIZACION DE CLUSTERS CON PCA
# ============================================================

def visualizar_clusters(X, etiquetas):

    print("\n====================================")
    print("9. VISUALIZACION PCA")
    print("====================================")

    pca = PCA(n_components=2)

    componentes = pca.fit_transform(X)

    grafico = pd.DataFrame({
        "Componente 1": componentes[:, 0],
        "Componente 2": componentes[:, 1],
        "Cluster": etiquetas.astype(str)
    })

    plt.figure(figsize=(10, 7))

    sns.scatterplot(
        data=grafico,
        x="Componente 1",
        y="Componente 2",
        hue="Cluster",
        palette="tab10",
        alpha=0.6,
        s=35
    )

    plt.title("Segmentación de usuarios de Steam mediante PCA")
    plt.tight_layout()

    plt.savefig(
        f"{CARPETA_RESULTADOS}/graficas/05_clusters_pca.png"
    )

    plt.show()
    plt.close()

    print(
        "Varianza explicada por los dos componentes:",
        round(sum(pca.explained_variance_ratio_) * 100, 2),
        "%"
    )


# ============================================================
# 12. INTERPRETACION DE LOS GRUPOS
# ============================================================

def interpretar_clusters(usuarios, etiquetas):

    print("\n====================================")
    print("10. PERFIL DE LOS CLUSTERS")
    print("====================================")

    perfiles = usuarios.copy()

    perfiles["cluster"] = etiquetas

    resumen = perfiles.groupby("cluster").agg(
        ["mean", "median", "count"]
    )

    print(resumen)

    resumen.to_csv(
        f"{CARPETA_RESULTADOS}/tablas/perfiles_clusters.csv"
    )

    # Guardar asignación de cada usuario.
    asignaciones = usuarios.copy()

    asignaciones["cluster"] = etiquetas

    asignaciones.to_csv(
        f"{CARPETA_RESULTADOS}/tablas/usuarios_segmentados.csv"
    )

    print("\nCantidad de usuarios por cluster:")
    print(perfiles["cluster"].value_counts().sort_index())

    return perfiles, resumen


# ============================================================
# 13. GENERAR INFORME AUTOMATICO
# ============================================================

def generar_informe(datos, usuarios, evaluacion, perfiles):

    print("\n====================================")
    print("11. GENERACION DEL INFORME")
    print("====================================")

    informe = f"""
PROYECTO FINAL DE MACHINE LEARNING

TITULO:
Segmentacion de usuarios de Steam mediante tecnicas
de aprendizaje no supervisado.

1. DEFINICION DEL PROBLEMA

Las plataformas digitales de videojuegos almacenan grandes
cantidades de informacion sobre sus usuarios. Sin embargo,
los usuarios presentan diferentes habitos de compra y juego.

El objetivo de este proyecto es identificar grupos de usuarios
con comportamientos similares utilizando tecnicas de clustering.

Pregunta de investigacion:

¿Es posible identificar segmentos de usuarios de Steam
a partir de sus patrones de compra y horas de juego?

2. OBTENCION Y COMPRENSION DE LOS DATOS

Fuente: Kaggle - Steam Video Games.

Dimensiones originales: {datos.shape}

Usuarios unicos: {datos['user_id'].nunique()}

Videojuegos unicos: {datos['game'].nunique()}

3. ANALISIS EXPLORATORIO

Se analizaron las variables, los valores nulos, los duplicados,
las estadisticas descriptivas, las horas de juego y los
videojuegos con mayor cantidad de usuarios.

4. PREPARACION DE DATOS

Se limpiaron registros incompletos y duplicados.
Se crearon variables por usuario:
- Total de compras.
- Total de horas jugadas.
- Juegos utilizados.
- Promedio de horas por juego.
- Juegos comprados no utilizados.
- Proporcion de juegos jugados frente a comprados.

Se aplico transformacion logaritmica y RobustScaler.

Cantidad de usuarios para el modelado: {len(usuarios)}

5. MODELADO

Se utilizaron dos algoritmos:
- K-Means.
- Agglomerative Clustering.

PCA se utilizo como herramienta de visualizacion.

6. EVALUACION

{evaluacion.to_string(index=False)}

7. CONCLUSIONES

El proyecto permite identificar segmentos de usuarios con
comportamientos similares. Estos resultados pueden apoyar
estrategias de recomendacion, marketing y fidelizacion.

Las metricas y los perfiles de cada cluster deben interpretarse
conjuntamente para determinar la calidad y utilidad de los grupos.

Limitaciones:
- Los datos representan registros historicos.
- Las horas de juego pueden presentar valores extremos.
- Los resultados dependen de las variables seleccionadas.
- El clustering identifica similitudes, no causalidad.

Posibles mejoras:
- Incorporar fechas y generos de videojuegos.
- Utilizar datos mas recientes.
- Probar otros algoritmos.
- Validar los segmentos mediante pruebas de negocio.
"""

    ruta = f"{CARPETA_RESULTADOS}/informe_final.txt"

    with open(ruta, "w", encoding="utf-8") as archivo:
        archivo.write(informe)

    print("Informe generado:", ruta)


# ============================================================
# 14. EJECUCION GENERAL DEL PROYECTO
# ============================================================

def main():

    print("\n")
    print("****************************************")
    print(" PROYECTO FINAL - MACHINE LEARNING")
    print(" SEGMENTACION DE USUARIOS DE STEAM")
    print("****************************************")

    # Paso 1
    datos = cargar_datos()

    # Paso 2
    analisis_exploratorio(datos)

    # Paso 3
    usuarios = preparar_datos(datos)

    if len(usuarios) < 3:
        raise ValueError(
            "Se necesitan al menos tres usuarios para realizar clustering."
        )

    # Paso 4
    detectar_atipicos(usuarios)

    # Paso 5
    X = escalar_datos(usuarios)

    # Se toma una muestra fija para comparar modelos.
    rng = np.random.RandomState(42)
    tamano_muestra = min(5000, len(X))
    indices_muestra = np.sort(
        rng.choice(
            len(X),
            size=tamano_muestra,
            replace=False
        )
    )

    # Paso 6
    kmeans, etiquetas_kmeans, mejor_k = modelo_kmeans(X)

    # Paso 7
    jerarquico, etiquetas_jerarquico = modelo_jerarquico(
        X,
        mejor_k,
        indices_muestra
    )

    # Paso 8
    evaluacion = evaluar_modelos(
        X,
        etiquetas_kmeans,
        indices_muestra,
        etiquetas_jerarquico
    )

    # Paso 9
    visualizar_clusters(X, etiquetas_kmeans)

    # Paso 10
    perfiles, resumen = interpretar_clusters(
        usuarios,
        etiquetas_kmeans
    )

    # Paso 11
    generar_informe(
        datos,
        usuarios,
        evaluacion,
        perfiles
    )

    print("\n****************************************")
    print(" PROYECTO FINALIZADO CORRECTAMENTE")
    print("****************************************")

    print("\nRevisa la carpeta resultados.")
    print("Allí encontrarás las gráficas, tablas e informe.")


if __name__ == "__main__":
    main()


