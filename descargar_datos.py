from ucimlrepo import fetch_ucirepo

# Descargar el dataset de impagos de tarjetas
datos = fetch_ucirepo(id=350)
df = datos.data.features.copy()

# Poner nombres claros a las columnas
meses = ["sep", "ago", "jul", "jun", "may", "abr"]
df.columns = (
    ["limite", "sexo", "educacion", "estado_civil", "edad"]
    + [f"retraso_{m}" for m in meses]
    + [f"factura_{m}" for m in meses]
    + [f"pago_{m}" for m in meses]
)
df["impago"] = datos.data.targets.iloc[:, 0]

# Guardar y mirar los datos
df.to_csv("datos/clientes.csv", index=False)

print(df.shape)
print(df["impago"].mean())
print(df["educacion"].value_counts())
print(df["retraso_sep"].value_counts())