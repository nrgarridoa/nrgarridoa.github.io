---
title: "El modelo optimista"
hilo: ley-que-no-cuadra
order: 1
numeric: true
tool: Python
area: "Planta y balance de metal"
level: Básico
minutes: 15
summary: "El modelo de bloques promete más cobre del que llega a la planta. ¿Desde cuándo?"
escenario: "En la reunión de conciliación mina–planta, geología dice que el mineral entregado tenía una ley mayor a la que reporta el laboratorio de la planta. Nadie sabe desde cuándo. Tienes un mes de datos diarios: toneladas tratadas, ley de cabeza medida en planta y la ley que predijo el modelo de bloques."
mision: "¿Desde qué día del mes el modelo sobreestima la ley de forma sostenida?"
formato: "Considera que hay sobreestimación sostenida cuando la diferencia (modelo − planta) supera 0.06 %Cu y se mantiene hasta el final del mes. Responde con el día del mes, por ejemplo 7."
files: [planta_diaria.csv]
starter: |
  import pandas as pd

  d = pd.read_csv("planta_diaria.csv", parse_dates=["fecha"])
  d.head()
hints:
  - "Crea una columna con la diferencia entre las dos leyes: d[\"dif\"] = d[\"ley_modelo\"] - d[\"ley_cabeza\"]."
  - "Mira cómo se comporta dif a lo largo de los días. Un d[\"dif\"].plot() o simplemente la tabla ordenada por fecha te muestra dónde cambia."
  - "Filtra los días con dif > 0.06 y observa el primero a partir del cual ya no vuelve a bajar: d[d[\"dif\"] > 0.06][\"fecha\"].dt.day."
answers:
  - 3fdba35f04dc8c462986c992bcf875546257113072a909c162f7e470e581e278
hallazgo: "A partir del día 13 el modelo sobreestima la ley en unos 0.12 %Cu. Antes de esa fecha la diferencia es solo ruido. Coincide con un cambio de mineral en el frente, y la gerencia de planta te comparte los parámetros de proceso: la recuperación también empezó a caer."
curso: python-mineria
---
La diferencia entre el modelo y la planta se comporta como ruido hasta cierta fecha, y luego se desplaza hacia arriba y se queda ahí.

```python
import pandas as pd

d = pd.read_csv("planta_diaria.csv", parse_dates=["fecha"])
d["dif"] = d["ley_modelo"] - d["ley_cabeza"]

d[["fecha", "dif"]].round(3)        # se ve el salto
d[d["dif"] > 0.06]["fecha"].dt.day  # días con sobreestimación
```

Hasta el día 12 la diferencia oscila alrededor de cero (±0.04). Desde el día 13 queda alrededor de +0.12 %Cu y no vuelve. Esa sobreestimación sostenida no es un error de muestreo: es un cambio real, por ejemplo un dominio geológico que el modelo no representa bien.

**Lección:** para decidir si una diferencia es ruido o es un cambio, mira cuándo se desplaza el nivel y si se sostiene. Un promedio del mes completo habría escondido la fecha.
