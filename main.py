# limpieza_simple.py
import pandas as pd
from feature_engine.imputation import MeanMedianImputer, CategoricalImputer
from feature_engine.outliers import Winsorizer
from sklearn.pipeline import Pipeline

# Cargar
df = pd.read_csv("clientes_banco_sucio.csv", sep=";")

# Corregir valores de negocio
df["DiasMora"] = df["DiasMora"].clip(lower=0)  # No puede haber días negativos

# Pipeline simple
pipeline = Pipeline([
    ("impute_edad", MeanMedianImputer(imputation_method="median", variables=["Edad"])),
    ("impute_ingreso", MeanMedianImputer(imputation_method="median", variables=["IngresoMensual"])),
    ("impute_score", MeanMedianImputer(imputation_method="median", variables=["ScoreCredito"])),
    ("impute_ciudad", CategoricalImputer(variables=["Ciudad"], fill_value="Desconocido")),
    ("impute_producto", CategoricalImputer(variables=["ProductoContratado"], fill_value="Sin Producto")),
    ("winsor_ingreso", Winsorizer(capping_method="iqr", tail="both", fold=1.5, variables=["IngresoMensual"])),
    ("winsor_mora", Winsorizer(capping_method="iqr", tail="right", fold=1.5, variables=["DiasMora"])),
])

df_limpio = pipeline.fit_transform(df)

print("✅ Datos limpios (versión humana):\n")
print(df_limpio)

df_limpio.to_csv("clientes_banco_limpio_humano.csv", index=False, sep=";")
print("\n💾 Guardado como 'clientes_banco_limpio_humano.csv'")