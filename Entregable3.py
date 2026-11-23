

# 1. IMPORTAR LIBRERÍAS


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")


# 2. CARGAR DATASET


df = pd.read_csv(
    "../data/raw/Sample - Superstore.csv",
    encoding="latin-1"
)


# 3. EXPLORACIÓN INICIAL


print("Primeras filas:")
display(df.head())

print("Dimensiones:", df.shape)

print("\nInformación:")
df.info()

print("\nEstadísticas descriptivas:")
display(df.describe())


# 4. DATOS NULOS


print("\nValores nulos:")
print(df.isnull().sum())

print("\nPorcentaje de nulos:")
print((df.isnull().mean() * 100).round(2))


# 5. DATOS DUPLICADOS


print("Duplicados:", df.duplicated().sum())


# 6. LIMPIEZA


df.columns = df.columns.str.strip()

df = df.drop_duplicates().copy()

# Convertir fechas
df["Order Date"] = pd.to_datetime(
    df["Order Date"], errors="coerce"
)

df["Ship Date"] = pd.to_datetime(
    df["Ship Date"], errors="coerce"
)

# Corregir valores faltantes
if "Postal Code" in df.columns:
    df["Postal Code"] = df["Postal Code"].fillna(0)

# Eliminar registros sin información esencial
df = df.dropna(
    subset=["Order Date", "Sales", "Profit"]
).copy()


# 7. TRANSFORMACIÓN DE VARIABLES


df["Order Year"] = df["Order Date"].dt.year

df["Order Month"] = df["Order Date"].dt.month

df["Month Name"] = df["Order Date"].dt.month_name()

df["Profit Margin"] = np.where(
    df["Sales"] != 0,
    (df["Profit"] / df["Sales"]) * 100,
    np.nan
)

df["Shipping Days"] = (
    df["Ship Date"] - df["Order Date"]
).dt.days

# Clasificar descuentos
df["Discount Level"] = pd.cut(
    df["Discount"],
    bins=[-0.001, 0, 0.2, 0.4, 1],
    labels=["No Discount", "Low", "Medium", "High"]
)


# 8. FILTRADO Y SELECCIÓN


sales_data = df[
    ["Order Date", "Category", "Sub-Category",
     "Region", "Segment", "Sales", "Profit",
     "Discount", "Quantity"]
].copy()


# 9. AGRUPACIONES


sales_category = df.groupby("Category")[
    ["Sales", "Profit"]
].sum().sort_values("Sales", ascending=False)

sales_region = df.groupby("Region")[
    ["Sales", "Profit"]
].sum()

sales_segment = df.groupby("Segment")[
    ["Sales", "Profit"]
].sum()

print("\nVentas por categoría:")
display(sales_category)

print("\nVentas por región:")
display(sales_region)

print("\nVentas por segmento:")
display(sales_segment)


# 10. EXPORTAR DATASET LIMPIO


df.to_csv(
    "../data/processed/superstore_clean.csv",
    index=False
)

print("Proceso de limpieza completado.")





# PREGUNTA 1: ¿Qué categoría genera más ventas?


category_sales = df.groupby("Category")["Sales"].sum().sort_values()

plt.figure(figsize=(9, 5))
category_sales.plot(kind="barh")
plt.title("Total Sales by Product Category")
plt.xlabel("Total Sales ($)")
plt.ylabel("Category")
plt.tight_layout()
plt.savefig("../images/sales_by_category.png")
plt.show()



# PREGUNTA 2: ¿Qué región genera más ganancias?


region_profit = df.groupby("Region")["Profit"].sum().sort_values()

plt.figure(figsize=(9, 5))
region_profit.plot(kind="barh")
plt.title("Total Profit by Region")
plt.xlabel("Total Profit ($)")
plt.ylabel("Region")
plt.tight_layout()
plt.savefig("../images/profit_by_region.png")
plt.show()



# PREGUNTA 3: ¿Cómo evolucionan las ventas?


monthly_sales = df.groupby(
    df["Order Date"].dt.to_period("M")
)["Sales"].sum()

monthly_sales.index = monthly_sales.index.to_timestamp()

plt.figure(figsize=(12, 5))
plt.plot(monthly_sales.index, monthly_sales.values,
         marker="o", label="Sales")

plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Sales ($)")
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("../images/monthly_sales.png")
plt.show()



# PREGUNTA 4: ¿Qué subcategorías generan pérdidas?


subcategory_profit = df.groupby(
    "Sub-Category"
)["Profit"].sum().sort_values()

plt.figure(figsize=(10, 7))
subcategory_profit.plot(kind="barh")
plt.axvline(0, color="black", linewidth=0.8)

plt.title("Profit by Product Sub-Category")
plt.xlabel("Total Profit ($)")
plt.ylabel("Sub-Category")
plt.tight_layout()
plt.savefig("../images/profit_by_subcategory.png")
plt.show()



# PREGUNTA 5: ¿Cómo afectan los descuentos
# a las ganancias?


plt.figure(figsize=(9, 5))

sns.scatterplot(
    data=df,
    x="Discount",
    y="Profit",
    hue="Category",
    alpha=0.5
)

plt.title("Relationship Between Discount and Profit")
plt.xlabel("Discount")
plt.ylabel("Profit ($)")
plt.legend(title="Category")
plt.tight_layout()
plt.savefig("../images/discount_vs_profit.png")
plt.show()



# PREGUNTA 6: ¿Qué segmento genera más ventas?


segment_sales = df.groupby("Segment")["Sales"].sum()

plt.figure(figsize=(8, 6))

plt.pie(
    segment_sales,
    labels=segment_sales.index,
    autopct="%1.1f%%",
    startangle=90
)

plt.title("Sales Distribution by Customer Segment")
plt.tight_layout()
plt.savefig("../images/sales_by_segment.png")
plt.show()


