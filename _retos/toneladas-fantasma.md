---
title: "Toneladas fantasma"
hilo: turno-noche
order: 1
tool: Python
area: "Carguío y acarreo"
level: Básico
minutes: 15
summary: "Cada mañana faltan toneladas en el turno noche. Encuentra dónde se esconden."
escenario: "Son las 6 de la mañana en Cerro Alto. El gerente de operaciones te escribe: el turno noche viene entregando menos mineral que el de día y nadie sabe por qué. Te deja un mes de registros de carguío: cada fila es un camión cargado por una de las cuatro palas."
mision: "¿Qué pala concentra la caída del turno noche?"
formato: "Responde con el código de la pala, por ejemplo PA-02."
files: [ciclos.csv]
starter: |
  import pandas as pd

  ciclos = pd.read_csv("ciclos.csv", parse_dates=["inicio"])
  ciclos.head()
hints:
  - "Empieza comparando el total de toneladas por turno: ciclos.groupby(\"turno\")[\"toneladas\"].sum()."
  - "La caída puede no ser pareja entre equipos. Agrupa por pala y por turno al mismo tiempo."
  - "ciclos.pivot_table(index=\"pala\", columns=\"turno\", values=\"toneladas\", aggfunc=\"sum\") te deja día y noche lado a lado. Calcula cuánto baja la noche respecto del día en cada pala."
answers:
  - 5076e4fe81f40ed9c25ef130e601a54a20370e1277d9a49b02e7e81e9b6f2c6a
hallazgo: "Una sola pala, la PA-03, entrega cerca de 15 % menos de noche que de día. Las otras tres rinden igual en los dos turnos. Con eso, operaciones te entrega el registro de paradas de esa pala."
curso: python-mineria
---
Una tabla dinámica por pala y turno separa el problema en un solo paso. El resto del trabajo es poner la caída en porcentaje para comparar equipos distintos con la misma vara.

```python
import pandas as pd

ciclos = pd.read_csv("ciclos.csv", parse_dates=["inicio"])
tabla = ciclos.pivot_table(index="pala", columns="turno", values="toneladas", aggfunc="sum")
tabla["caida_%"] = (1 - tabla["noche"] / tabla["dia"]) * 100
tabla.round(1)
```

La caída de PA-03 es cercana a 15 %, mientras que las otras palas se mueven alrededor de cero (algunas incluso rinden un poco más de noche). Mirar solo el total del turno habría diluido el problema: es una pala de cuatro y por eso el efecto global se ve en torno a 3 %.

**Lección:** antes de buscar causas, localiza dónde está la diferencia. Agrupar por dos variables a la vez suele hacerlo evidente.
