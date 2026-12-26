import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

train = pd.read_csv("datos/train.csv")
test = pd.read_csv("datos/test.csv")

X_train, y_train = train.drop(columns="impago"), train["impago"]
X_test, y_test = test.drop(columns="impago"), test["impago"]

modelos = {
    "Sin limites": RandomForestClassifier(
        n_estimators=300, random_state=42, n_jobs=-1
    ),
    "Limitado": RandomForestClassifier(
        n_estimators=300, max_depth=8, min_samples_leaf=50,
        random_state=42, n_jobs=-1
    ),
}

for nombre, modelo in modelos.items():
    modelo.fit(X_train, y_train)
    auc_train = roc_auc_score(y_train, modelo.predict_proba(X_train)[:, 1])
    auc_test = roc_auc_score(y_test, modelo.predict_proba(X_test)[:, 1])
    print(nombre, "| train:", round(auc_train, 3), "| test:", round(auc_test, 3))

# Calibración del bosque limitado
res = pd.DataFrame({
    "predicho": modelos["Limitado"].predict_proba(X_test)[:, 1],
    "real": y_test,
})
res["grupo"] = pd.qcut(res["predicho"], 10, labels=range(1, 11))
print(res.groupby("grupo", observed=True)[["predicho", "real"]].mean().round(3))

# Gini y KS
from sklearn.metrics import roc_curve

pd_test = modelos["Limitado"].predict_proba(X_test)[:, 1]
buenos, malos, cortes = roc_curve(y_test, pd_test)
mejor = (malos - buenos).argmax()

print("Gini:", round(2 * roc_auc_score(y_test, pd_test) - 1, 3))
print("KS:", round(malos[mejor] - buenos[mejor], 3))
print("Mejor corte de PD:", round(cortes[mejor], 3))
print("Malos rechazados:", round(malos[mejor], 3))
print("Buenos rechazados:", round(buenos[mejor], 3))