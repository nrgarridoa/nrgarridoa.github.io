---
title: "Siete de cada cien"
hilo: indicador-engana
order: 4
numeric: true
tool: Power BI
engine: bi
area: "Mantenimiento y confiabilidad"
level: Intermedio
minutes: 20
summary: "¿Cuántas filas arrastran el promedio? Cuéntalas con DAX."
after: el-mes-negro
escenario: "En la reunión de cierre, Operaciones dice que el 86 % del tablero se debe a «unos pocos registros» con disponibilidad muy baja. Antes de darles la razón, quieres saber cuántos son exactamente. Un registro es un equipo en un mes; consideras «muy baja» una disponibilidad_pct menor a 50."
mision: "¿Cuántos registros equipo-mes tienen una disponibilidad_pct menor a 50?"
formato: "Escribe una medida con COUNTROWS y FILTER y léela en una tarjeta (sin eje). Responde con el número."
files: [disponibilidad.csv]
hints:
  - "Quieres contar filas que cumplen una condición. En DAX se recorre la tabla con FILTER y se cuenta con COUNTROWS."
  - "Filas bajas = COUNTROWS(FILTER(disponibilidad, disponibilidad[disponibilidad_pct] < 50))"
  - "Otra forma equivalente: CALCULATE(COUNTROWS(disponibilidad), disponibilidad[disponibilidad_pct] < 50). Deja el Eje vacío para ver un solo número."
answers:
  - 19581e27de7ced00ff1ce50b2047e7a567c76b1cbaebabe5ef03f7c3017bb5b7
hallazgo: "Son 9 registros de 126 (7 %). Pero esos 9 suman apenas 0.3 % de las horas programadas. Operaciones tiene razón en que son pocos, y por eso el promedio simple de 86 % engaña, mientras la medida de 90 % casi no los nota."
---
Dos formas de escribir lo mismo en DAX.

```dax
Filas bajas =
COUNTROWS(
    FILTER(disponibilidad, disponibilidad[disponibilidad_pct] < 50)
)
```

```dax
Filas bajas =
CALCULATE(COUNTROWS(disponibilidad), disponibilidad[disponibilidad_pct] < 50)
```

`FILTER` recorre la tabla fila por fila y se queda con las que cumplen; `COUNTROWS` las cuenta. En la segunda versión, `CALCULATE` cambia el contexto de filtro de la medida, sin recorrer la tabla explícitamente.

El resultado es 9 registros de 126. Para ver cuánto pesan, basta otra medida:

```dax
Peso en horas =
DIVIDE(
    CALCULATE(SUM(disponibilidad[horas_programadas]), disponibilidad[disponibilidad_pct] < 50),
    SUM(disponibilidad[horas_programadas])
)
```

Esos 9 registros son el 7 % de las filas, pero solo el 0.3 % de las horas. Eso explica toda la diferencia entre 86 % y 90 %.

**Lección:** contar filas y medir horas son preguntas distintas. Cuando el promedio no cuadra, pregunta cuántas filas hay detrás y cuánto pesan.
