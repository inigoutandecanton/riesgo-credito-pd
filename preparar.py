import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("datos/clientes.csv")

# Códigos sin explicar pasan a "otros"
df["educacion"] = df["educacion"].replace({0: 4, 5: 4, 6: 4})
df["estado_civil"] = df["estado_civil"].replace({0: 3})

# No usamos el sexo para decidir sobre un crédito
df = df.drop(columns="sexo")

# 80 % para aprender, 20 % para el examen
train, test = train_test_split(
    df, test_size=0.2, random_state=42, stratify=df["impago"]
)

train.to_csv("datos/train.csv", index=False)
test.to_csv("datos/test.csv", index=False)

print(train.shape, train["impago"].mean())
print(test.shape, test["impago"].mean())