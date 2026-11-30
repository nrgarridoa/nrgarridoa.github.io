---
title: "Cobre en las colas"
hilo: ley-que-no-cuadra
order: 3
numeric: true
tool: Python
area: "Planta y balance de metal"
level: Intermedio
minutes: 25
summary: "Cuánto cobre dejas ir cada mes por moler grueso. Pon la cifra."
after: sospechosos-habituales
escenario: "Planta propone cambiar los revestimientos del molino para volver al P80 de diseño, 135 µm. Mantenimiento pide justificación económica. Con la relación entre P80 y recuperación puedes estimar cuánto cobre fino se recuperaría de más en un mes parecido a este."
mision: "¿Cuántas toneladas de cobre fino se recuperarían de más al mes si el P80 volviera a 135 µm?"
formato: "Ajusta una recta recup_pct ~ p80_um con todos los días (np.polyfit(x, y, 1)) y estima la recuperación a 135 µm. Compárala con la recuperación real del mes (el promedio simple de recup_pct). Multiplica la diferencia por el cobre fino alimentado (suma de tms × ley_cabeza / 100). Responde en toneladas de cobre fino, redondeado a la decena (por ejemplo 40)."
files: [planta_diaria.csv, planta_proceso.csv]
starter: |
  import numpy as np
  import pandas as pd

  d = pd.read_csv("planta_diaria.csv", parse_dates=["fecha"])
  p = pd.read_csv("planta_proceso.csv", parse_dates=["fecha"])
  df = d.merge(p, on="fecha")
  df.head()
hints:
  - "Calcula tres cosas por separado: la recta, la recuperación esperada a 135 µm y el cobre fino alimentado del mes."
  - "pendiente, base = np.polyfit(df[\"p80_um\"], df[\"recup_pct\"], 1); rec_135 = pendiente * 135 + base. Después, rec_real = df[\"recup_pct\"].mean()."
  - "Cobre fino alimentado = (df[\"tms\"] * df[\"ley_cabeza\"] / 100).sum(). La ganancia es (rec_135 - rec_real) / 100 * cobre_fino. Redondea con round(valor, -1)."
answers:
  - 1a6562590ef19d1045d06c4055742d38288e9e6dcd71ccde5cee80f1d5a774eb
  - 39fa9ec190eee7b6f4dff1100d6343e10918d044c75eac8f9e9a2596173f80c9
  - ff5a1ae012afa5d4c889c50ad427aaf545d31a4fac04ffc1c4d03d403ba4250a
hallazgo: "Volver a 135 µm de P80 recuperaría cerca de 60 toneladas de cobre fino al mes. Con el precio del cobre, esa cifra es el argumento económico para cambiar los revestimientos del molino antes de que sigan desgastándose."
curso: python-mineria
---
Una regresión lineal simple convierte "se relacionan" en "cuánto vale".

```python
import numpy as np
import pandas as pd

d = pd.read_csv("planta_diaria.csv", parse_dates=["fecha"])
p = pd.read_csv("planta_proceso.csv", parse_dates=["fecha"])
df = d.merge(p, on="fecha")

pendiente, base = np.polyfit(df["p80_um"], df["recup_pct"], 1)
rec_135 = pendiente * 135 + base          # recuperación esperada con el P80 de diseño
rec_real = df["recup_pct"].mean()          # recuperación real del mes

cobre_fino = (df["tms"] * df["ley_cabeza"] / 100).sum()   # t de Cu alimentadas
round((rec_135 - rec_real) / 100 * cobre_fino, -1)        # ≈ 60 t al mes
```

La pendiente es cercana a −0.1 puntos de recuperación por cada micra de P80. Con la molienda real del mes (alrededor de 144 µm de promedio) la recuperación fue 89.7 %, y con 135 µm sería 90.5 %. Ese 0.9 % sobre unas 6 600 t de cobre alimentado son unas 60 t de cobre fino al mes.

**Lección:** una pendiente es una herramienta de negocio. Mientras no la conviertas en toneladas o en dinero, el hallazgo no se compra.
