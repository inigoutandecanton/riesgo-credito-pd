# Modelo de probabilidad de impago (PD)

Modelo que estima la probabilidad de que un cliente de tarjeta de crédito no pague el mes siguiente. Compara una regresión logística con un Random Forest y comprueba si las probabilidades son creíbles, no solo si ordenan bien a los clientes.

## Resultados

Medidos sobre 6.000 clientes que los modelos no han visto al entrenar:

| Modelo | AUC train | AUC test | Gini test |
|---|---|---|---|
| Regresión logística | 0,729 | 0,709 | 0,418 |
| Random Forest sin límites | 1,000 | 0,756 | 0,512 |
| **Random Forest limitado** | 0,802 | **0,774** | **0,548** |

- **Sobreajuste:** sin límites, el Random Forest memoriza los datos de entrenamiento (AUC de 1,000) y rinde peor con clientes nuevos. Limitar la profundidad y el tamaño de las hojas lo corrige.
- **Separación:** KS de 0,427.
- **Concentración del riesgo:** el 20 % de clientes con mayor PD reúne alrededor de la mitad de los impagos.

### Calibración

Clientes del test ordenados por PD y divididos en 10 grupos. La diferencia entre la PD media y el impago real no pasa de unos 3 puntos en ningún grupo.

![Calibración](imagenes/calibracion.png)

### Variables más importantes

![Importancia de variables](imagenes/importancia.png)

La importancia indica cuánto usa el modelo cada variable, no que sea la causa del impago.

### Punto de corte

El KS máximo se alcanza con una PD de 0,223. Rechazar a los clientes por encima de ese valor evitaría el 62 % de los impagos, pero también rechazaría al 19 % de los clientes que sí pagan. No tiene por qué ser el mejor corte para un banco: depende de lo que cuesta un impago y de lo que se deja de ganar con un buen cliente.

## Datos

[Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) (UCI Machine Learning Repository, licencia CC BY 4.0): 30.000 clientes de Taiwán en 2005, con un 22 % de impagos.

## Decisiones

- **Sexo:** se excluye para no basar una decisión de crédito en él.
- **Códigos sin documentar:** los valores de educación y estado civil que no explica la documentación se agrupan en "otros".
- **Reparto:** 80 % entrenamiento y 20 % test, con la misma proporción de impagos en ambos.

## Limitaciones

- **Sin validación en el tiempo:** los datos cubren un solo periodo, así que no se sabe cómo respondería el modelo ante un cambio económico.
- **Datos antiguos y de un solo país:** los resultados no se pueden trasladar a una cartera actual.
- **Estados de pago sin explicar:** los valores 0 y -2 no aparecen en la documentación y se han dejado como están.
- **Ajuste sencillo:** los límites del Random Forest se fijaron a mano, sin validación cruzada.
- **Punto de corte optimista:** se eligió sobre el propio test.
- **Edad y estado civil:** se mantienen en el modelo, pero en un uso real habría que revisar si es legal y justo usarlos.

## Cómo ejecutarlo

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
mkdir datos

python descargar_datos.py
python preparar.py
python modelo_logistico.py
python modelo_bosque.py
python graficos.py
```
