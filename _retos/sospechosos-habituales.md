---
title: "Sospechosos habituales"
hilo: ley-que-no-cuadra
order: 2
tool: Python
area: "Planta y balance de metal"
level: Básico
minutes: 15
summary: "La recuperación cae. Cuatro variables de proceso, un solo culpable."
after: el-modelo-optimista
escenario: "Con el mineral nuevo, la recuperación de cobre en flotación bajó. El jefe de planta tiene cuatro sospechosos y cada operador defiende al suyo: el tamaño de la molienda (P80), el pH, la dosis de colector y el porcentaje de sólidos. Tienes el registro diario de las cuatro y de la recuperación."
mision: "¿Qué variable de proceso se relaciona más con la recuperación?"
formato: "Responde con el nombre de la columna, por ejemplo ph."
files: [planta_proceso.csv]
starter: |
  import pandas as pd

  p = pd.read_csv("planta_proceso.csv", parse_dates=["fecha"])
  p.head()
hints:
  - "La recuperación es la columna recup_pct. Las otras cuatro (p80_um, ph, dosis_colector_gpt, solidos_pct) son los sospechosos."
  - "pandas calcula la correlación entre todas las columnas numéricas de una vez con p.corr(numeric_only=True)."
  - "Quédate con la columna de recup_pct: p.corr(numeric_only=True)[\"recup_pct\"]. La que más se aleja de cero (en cualquier sentido) es la relación más fuerte."
answers:
  - ada0e3f3abd5f9cf412ec699389e5690a387d0ecbcedb7c59057b35cf8fc901b
  - 537e06560cf00960a8a5e560a95189d13e9aa929e6223ddd7ce447aea793488c
hallazgo: "La recuperación se mueve con el P80 (el tamaño de la molienda): correlación cercana a −0.97. Cuanto más gruesa la molienda, menos cobre se recupera. El pH, el colector y el porcentaje de sólidos no explican la caída."
curso: python-mineria
---
Una matriz de correlación ordena a los sospechosos en un solo paso.

```python
import pandas as pd

p = pd.read_csv("planta_proceso.csv", parse_dates=["fecha"])
p.corr(numeric_only=True)["recup_pct"].round(2)
```

El P80 tiene una correlación de −0.97 con la recuperación: a mayor tamaño, menor recuperación. Las otras tres variables quedan por debajo de 0.25 en valor absoluto, es decir, prácticamente no explican nada. El pH y el colector, que tanto se discutían, no son el problema.

**Lección:** la correlación no prueba causa, pero ordena las hipótesis y ahorra semanas de discusión. Para pasar de "se relacionan" a "cuánto vale", falta ajustar una recta, y eso es lo que sigue.
