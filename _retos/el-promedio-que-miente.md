---
title: "El promedio que miente"
hilo: indicador-engana
order: 1
numeric: true
tool: Power BI
engine: bi
area: "Mantenimiento y confiabilidad"
level: Básico
minutes: 20
summary: "El tablero dice 86 % de disponibilidad. Escribe la medida correcta en DAX y averigua cuál es el real."
escenario: "El tablero de gerencia muestra una disponibilidad mecánica de 86 % para la flota de camiones en el semestre, y el contrato con el proveedor exige 90 %. Mantenimiento asegura que la flota cumple. Cada fila de la tabla es un equipo en un mes, con sus horas programadas, sus horas operativas y la disponibilidad que el sistema calculó."
mision: "¿Cuál es la disponibilidad real de la flota en el semestre?"
formato: "La disponibilidad real es la suma de horas operativas dividida entre la suma de horas programadas. Responde con el porcentaje redondeado al entero, por ejemplo 75."
files: [disponibilidad.csv]
hints:
  - "Primero reproduce el 86 %: arrastra disponibilidad_pct a Valores y elige Promedio en su selector. Sin eje, verás una tarjeta con el valor."
  - "Un promedio de porcentajes da el mismo peso a un equipo con 20 horas programadas que a uno con 700. Necesitas una medida: pulsa «Nueva medida» y escribe una razón entre dos sumas."
  - "Disponibilidad = DIVIDE(SUM(disponibilidad[horas_operativas]), SUM(disponibilidad[horas_programadas])). Elige el formato Porcentaje al guardarla y lee la tarjeta."
answers:
  - 69f59c273b6e669ac32a6dd5e1b2cb63333d8b004f9696447aee2d422ce63763
hallazgo: "La disponibilidad real es 90 %, no 86 %. El promedio de la columna castigaba a la flota por unas pocas filas con muy pocas horas programadas (equipos en overhaul), que pesaban igual que un mes completo de operación. Con la razón de sumas, cada hora pesa lo mismo."
---
Hay dos formas de resumir una columna de porcentajes, y no dan lo mismo.

**Visual 1: el indicador del tablero.** `disponibilidad_pct` en Valores con *Promedio*. Da cerca de 86 %. Cada fila cuenta igual, tenga 20 o 700 horas programadas.

**Visual 2: el indicador correcto.** Una medida en DAX que suma primero y divide después:

```dax
Disponibilidad =
DIVIDE(
    SUM(disponibilidad[horas_operativas]),
    SUM(disponibilidad[horas_programadas])
)
```

Con formato *Porcentaje* da cerca de 90 %.

Los equipos en overhaul tienen pocas horas programadas y una disponibilidad muy baja. En el promedio simple esas filas pesan lo mismo que las demás y arrastran el resultado hacia abajo. En la razón de sumas pesan lo que corresponde: casi nada.

**Lección:** un porcentaje se agrega sumando antes de dividir, no promediando los cocientes. Es el error más frecuente al armar indicadores en un tablero. En Power BI se evita con una medida (`DIVIDE(SUM(...), SUM(...))`) en lugar de promediar la columna, y `DIVIDE` además evita el error de dividir entre cero.
