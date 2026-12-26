import os
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

train = pd.read_csv("datos/train.csv")
test = pd.read_csv("datos/test.csv")
X_train, y_train = train.drop(columns="impago"), train["impago"]
X_test, y_test = test.drop(columns="impago"), test["impago"]

modelo = RandomForestClassifier(
    n_estimators=300, max_depth=8, min_samples_leaf=50,
    random_state=42, n_jobs=-1
).fit(X_train, y_train)

os.makedirs("imagenes", exist_ok=True)

# 1. Calibración
res = pd.DataFrame({"predicho": modelo.predict_proba(X_test)[:, 1], "real": y_test})
res["grupo"] = pd.qcut(res["predicho"], 10, labels=range(1, 11))
tabla = res.groupby("grupo", observed=True)[["predicho", "real"]].mean()

plt.figure(figsize=(6, 6))
plt.plot([0, 0.8], [0, 0.8], "--", color="gray", label="Calibración perfecta")
plt.plot(tabla["predicho"], tabla["real"], "o-", label="Random Forest")
plt.xlabel("PD predicha")
plt.ylabel("Impago real")
plt.title("Calibración en test")
plt.legend()
plt.savefig("imagenes/calibracion.png", dpi=150, bbox_inches="tight")

# 2. Importancia de variables
imp = pd.Series(modelo.feature_importances_, index=X_train.columns)
imp = imp.sort_values().tail(8)

plt.figure(figsize=(7, 4))
imp.plot.barh()
plt.xlabel("Importancia")
plt.title("Las 8 variables más importantes")
plt.savefig("imagenes/importancia.png", dpi=150, bbox_inches="tight")

print(imp.sort_values(ascending=False).round(3))