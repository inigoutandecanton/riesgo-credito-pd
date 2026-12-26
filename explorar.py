import pandas as pd

df = pd.read_csv("datos/clientes.csv")

# Para cada nivel de retraso: cuántos clientes hay y qué parte no pagó
tabla = df.groupby("retraso_sep")["impago"].agg(["count", "mean"])
print(tabla)