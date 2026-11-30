---
title: "La roca que más pesa"
hilo: costo-voladura
order: 1
numeric: true
tool: Excel
engine: sheet
area: "Perforación y voladura"
level: Básico
minutes: 10
summary: "Tres meses de voladuras en una hoja. Empieza por saber cuánta roca dura se voló."
escenario: "La Gerencia de Perforación y Voladura alerta que el costo de explosivos por tonelada se disparó en el trimestre, y quiere saber dónde. Te entrega el registro de voladuras de marzo a mayo: una fila por voladura, con su malla, el tipo de roca, el explosivo usado, los kg de explosivo y las toneladas rotas. Antes de buscar el sobrecosto, hay que ordenar el terreno."
mision: "¿Cuántas toneladas se volaron en roca Dura durante el trimestre?"
formato: "Usa una fórmula, no calcules a mano. Responde con las toneladas, como número entero."
files: [voladuras.csv, precios.csv]
hints:
  - "En la hoja voladuras, la columna D tiene el tipo de roca y la columna I las toneladas. Necesitas sumar las toneladas solo de las filas cuya roca sea Dura."
  - "La función es SUMAR.SI (en inglés SUMIF): SUMAR.SI(rango_donde_buscar; criterio; rango_a_sumar)."
  - "=SUMAR.SI(D2:D116;\"Dura\";I2:I116). Escríbela en una celda libre, por ejemplo L1, y lee el resultado."
answers:
  - 680782b29a8c293b444bbbd48346b6a17f7a5e55e5fb93e2907162f25fdcc9aa
hallazgo: "La roca Dura suma 1 774 083 toneladas, el 38 % de todo lo volado, y concentra cuatro mallas: M-09, M-10, M-11 y M-12. Es la roca más cara de volar, así que ahí empieza la búsqueda."
---
Una sola función responde la pregunta, y por eso conviene conocerla bien.

```text
=SUMAR.SI(D2:D116; "Dura"; I2:I116)
```

`SUMAR.SI` recorre la columna de la roca (D), y por cada fila cuyo valor sea «Dura» suma lo que haya en la misma fila de la columna de toneladas (I). En inglés es `=SUMIF(D2:D116, "Dura", I2:I116)`; el simulador acepta ambas formas y tanto `;` como `,`.

Si prefieres no depender de dónde termina la tabla, puedes usar columnas completas: `=SUMAR.SI(D:D; "Dura"; I:I)`.

El resultado es 1 774 083 toneladas, un 38 % de los 4.7 millones de toneladas voladas en el trimestre.

**Lección:** `SUMAR.SI` es el primer paso para cortar una tabla por una categoría. Antes de mirar costos o factores, conviene saber cuánto pesa cada grupo.
