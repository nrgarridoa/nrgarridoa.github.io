---
title: "La hora muerta"
hilo: turno-noche
order: 2
numeric: true
tool: Python
area: "Carguío y acarreo"
level: Básico
minutes: 15
summary: "La pala sospechosa se detiene a diario. Descubre cuándo y por qué."
after: toneladas-fantasma
escenario: "Ya sabes qué pala pierde producción. Operaciones te entrega el registro de paradas del mes. Casi todo el tiempo perdido de esa pala parece tener el mismo motivo, y no es un fallo mecánico."
mision: "¿A qué hora del día empiezan esas paradas?"
formato: "Responde con la hora en formato de 0 a 23, por ejemplo 7 o 15."
files: [paradas.csv]
starter: |
  import pandas as pd

  paradas = pd.read_csv("paradas.csv", parse_dates=["inicio", "fin"])
  paradas.head()
hints:
  - "Filtra primero la pala del caso anterior: paradas[paradas[\"pala\"] == \"PA-03\"]."
  - "Suma los minutos por motivo (groupby(\"motivo\")[\"minutos\"].sum()) y quédate con el motivo que domina."
  - "Con las paradas de ese motivo, la hora de inicio se obtiene con .dt.hour. Cuenta cuántas empiezan en cada hora con value_counts()."
answers:
  - 9400f1b21cb527d7fa3d3eabba93557a18ebe7a2ca4e471cfe5e4c5b4ca7f767
hallazgo: "El motivo dominante es \"Sin operador\" y todas las paradas empiezan a las 19:00, justo en el cambio de guardia. El equipo está sano: la pérdida está en el relevo."
curso: python-mineria
---
Primero se aísla la pala y se mide qué motivo pesa más; luego se mira a qué hora empiezan esas paradas.

```python
import pandas as pd

paradas = pd.read_csv("paradas.csv", parse_dates=["inicio", "fin"])
p3 = paradas[paradas["pala"] == "PA-03"]

# 1) ¿qué motivo domina?
p3.groupby("motivo")["minutos"].sum().sort_values(ascending=False)

# 2) ¿a qué hora empiezan las paradas de ese motivo?
sin_op = p3[p3["motivo"] == "Sin operador"]
sin_op["inicio"].dt.hour.value_counts()
```

Las 28 paradas "Sin operador" empiezan en la hora 19, una por noche. Las demás causas (mantenimiento, falta de camiones, voladura) están repartidas a lo largo del turno y pesan mucho menos.

**Lección:** cuando una pérdida se repite siempre a la misma hora, casi nunca es el equipo: es un proceso. Cruzar el motivo con la hora de la parada lo hace visible.
