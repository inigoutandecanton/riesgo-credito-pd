import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

train = pd.read_csv("datos/train.csv")
test = pd.read_csv("datos/test.csv")

X_train, y_train = train.drop(columns="impago"), train["impago"]
X_test, y_test = test.drop(columns="impago"), test["impago"]

categorias = ["educacion", "estado_civil"]
numericas = [c for c in X_train.columns if c not in categorias]

preparar = make_column_transformer(
    (StandardScaler(), numericas),   # todas en la misma escala
    (OneHotEncoder(), categorias),   # una columna por categoría
)
modelo = make_pipeline(preparar, LogisticRegression(max_iter=1000))
modelo.fit(X_train, y_train)

pd_train = modelo.predict_proba(X_train)[:, 1]
pd_test = modelo.predict_proba(X_test)[:, 1]

print("PD de 5 clientes:", pd_test[:5].round(3))
print("AUC train:", round(roc_auc_score(y_train, pd_train), 3))
print("AUC test:", round(roc_auc_score(y_test, pd_test), 3))