---
title: "El promedio que miente"
hilo: indicador-engana
order: 1
numeric: true
tool: Power BI
engine: bi
area: "Mantenimiento y confiabilidad"
level: Básico
minutes: 15
summary: "El tablero dice 86 % de disponibilidad. Reconstruye el indicador y averigua cuál es el real."
escenario: "El tablero de gerencia muestra una disponibilidad mecánica de 86 % para la flota de camiones en el semestre, y el contrato con el proveedor exige 90 %. Mantenimiento asegura que la flota cumple. Cada fila de la tabla es un equipo en un mes, con sus horas programadas, sus horas operativas y la disponibilidad que el sistema calculó."
mision: "¿Cuál es la disponibilidad real de la flota en el semestre?"
formato: "La disponibilidad real es la suma de horas operativas dividida entre la suma de horas programadas. Responde con el porcentaje redondeado al entero, por ejemplo 75."
files: [disponibilidad.csv]
hints:
  - "Primero reproduce el 86 %: sin eje, medida Agregación, función Promedio, campo disponibilidad_pct."
  - "Un promedio de porcentajes da el mismo peso a un equipo con 20 horas programadas que a uno con 700. Cambia la medida a Razón de sumas."
  - "Numerador: horas_operativas. Denominador: horas_programadas. Deja activado el porcentaje y lee el valor de la tarjeta."
answers:
  - 69f59c273b6e669ac32a6dd5e1b2cb63333d8b004f9696447aee2d422ce63763
hallazgo: "La disponibilidad real es 90 %, no 86 %. El promedio de la columna castigaba a la flota por unas pocas filas con muy pocas horas programadas (equipos en overhaul), que pesaban igual que un mes completo de operación. Con la razón de sumas, cada hora pesa lo mismo."
---
Hay dos formas de resumir una columna de porcentajes, y no dan lo mismo.

**Visual 1: el indicador del tablero.** Sin eje; medida *Agregación*, función *Promedio*, campo `disponibilidad_pct`. Da cerca de 86 %. Cada fila cuenta igual, tenga 20 o 700 horas programadas.

**Visual 2: el indicador correcto.** Sin eje; medida *Razón de sumas*, numerador `horas_operativas`, denominador `horas_programadas`, en porcentaje. Da cerca de 90 %.

Los equipos en overhaul tienen pocas horas programadas y una disponibilidad muy baja. En el promedio simple esas filas pesan lo mismo que las demás y arrastran el resultado hacia abajo. En la razón de sumas pesan lo que corresponde: casi nada.

**Lección:** un porcentaje se agrega sumando antes de dividir, no promediando los cocientes. Es el error más frecuente al armar indicadores en un tablero, y en Power BI se evita con una medida (`DIVIDE(SUM(...), SUM(...))`) en lugar de promediar la columna.
