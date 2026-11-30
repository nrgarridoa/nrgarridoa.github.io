---
title: "El precio del relevo"
hilo: turno-noche
order: 3
numeric: true
tool: Python
area: "Carguío y acarreo"
level: Intermedio
minutes: 20
summary: "Convierte horas perdidas en toneladas y ponle cifra al problema."
after: la-hora-muerta
escenario: "El gerente quiere llevar el tema a comité, pero le piden una cifra: ¿cuánto mineral se pierde cada mes por el relevo de la PA-03? Con las paradas y los ciclos del mes puedes estimarlo."
mision: "¿Cuántas toneladas se pierden al mes por las paradas \"Sin operador\" de la PA-03?"
formato: "Usa como ritmo normal las toneladas por hora que mueve la PA-03 en el turno día, contando las 12 horas del turno. Responde en toneladas, redondeado al millar (por ejemplo 45000)."
files: [ciclos.csv, paradas.csv]
starter: |
  import pandas as pd

  ciclos = pd.read_csv("ciclos.csv", parse_dates=["inicio"])
  paradas = pd.read_csv("paradas.csv", parse_dates=["inicio", "fin"])
  DIAS = 28   # días del registro
hints:
  - "Necesitas dos números: el ritmo normal de la pala (t/h) y las horas que estuvo detenida por ese motivo."
  - "Ritmo: toneladas de PA-03 en turno día / (DIAS * 12). Horas perdidas: minutos de las paradas \"Sin operador\" de PA-03, divididos entre 60."
  - "Toneladas perdidas = horas perdidas × ritmo. Redondea con round(valor, -3)."
answers:
  - 88b1537ca1dfa3bea5b759bf4d18f480a6536d46be2e0ee723bacbae53f2321e
  - 976115fd624e149895f3c8b7587ac2d66ffbab83b731195422e79ac1d5d29b2a
  - 441f4abcd61ce9fec41cfab3c7a121c1ce044790493ab6fa6992ff849079d2f4
hallazgo: "El relevo de la PA-03 cuesta alrededor de 95 mil toneladas al mes. Con esa cifra el caso pasa a comité: la propuesta es hacer el cambio de guardia en caliente, con el operador entrante en la cabina antes de que salga el saliente."
curso: python-mineria
---
Se estima el ritmo normal de la pala con su turno día y se multiplica por las horas de parada.

```python
import pandas as pd

ciclos = pd.read_csv("ciclos.csv", parse_dates=["inicio"])
paradas = pd.read_csv("paradas.csv", parse_dates=["inicio", "fin"])
DIAS = 28

dia = ciclos[(ciclos["pala"] == "PA-03") & (ciclos["turno"] == "dia")]
ritmo = dia["toneladas"].sum() / (DIAS * 12)          # t por hora del turno

perdido = paradas[(paradas["pala"] == "PA-03") & (paradas["motivo"] == "Sin operador")]
horas = perdido["minutos"].sum() / 60

round(horas * ritmo, -3)                              # ≈ 95 000 t al mes
```

El resultado es del orden de 95 mil toneladas al mes. Es una estimación: asume que, sin la parada, la pala habría trabajado al ritmo del turno día. Aun así, es una cifra defendible ante un comité y es mucho más convincente que decir "de noche se produce menos".

**Lección:** convertir un hallazgo técnico en toneladas, horas o dinero es lo que hace que se tome una decisión.
