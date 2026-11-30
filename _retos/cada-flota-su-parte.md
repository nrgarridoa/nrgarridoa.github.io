---
title: "Cada flota, su parte"
hilo: indicador-engana
order: 5
numeric: true
tool: Power BI
engine: bi
area: "Mantenimiento y confiabilidad"
level: Avanzado
minutes: 25
summary: "Mide la participación de cada flota sin perder el total. Esto se hace con ALL."
after: siete-de-cada-cien
escenario: "El proveedor de la KOM 930E insiste en que el problema es de tamaño: «es la flota que más horas trabaja». Para comprobarlo necesitas la participación de cada flota en las horas operativas totales, y para eso cada fila del visual debe poder comparar su valor contra el total de todas las flotas."
mision: "¿Qué porcentaje de las horas operativas totales aporta la flota KOM 930E?"
formato: "Con la flota en el eje, escribe una medida que divida las horas operativas de cada flota entre las horas operativas de todas las flotas. Responde con el porcentaje redondeado al entero."
files: [disponibilidad.csv]
hints:
  - "Una medida evalúa en el contexto de cada fila del visual. Para el total sin filtrar por flota necesitas quitar ese filtro: CALCULATE(..., ALL(disponibilidad[flota]))."
  - "Participación = DIVIDE(SUM(disponibilidad[horas_operativas]), CALCULATE(SUM(disponibilidad[horas_operativas]), ALL(disponibilidad[flota])))"
  - "Arrastra flota a Eje, la medida a Valores y elige el formato Porcentaje. Lee la fila de KOM 930E."
answers:
  - 71ee45a3c0db9a9865f7313dd3372cf60dca6479d46261f3542eb9346e4a04d6
hallazgo: "La KOM 930E aporta 44 % de las horas operativas con 9 de los 21 equipos (43 %). Su peso es el esperado: su problema no es el tamaño sino la tasa. Con eso el expediente se cierra: el indicador mal calculado escondía el mes de abril y señalaba a la flota equivocada."
---
`ALL` quita el filtro que el eje impone a cada fila, y por eso permite comparar contra el total.

```dax
Participación =
DIVIDE(
    SUM(disponibilidad[horas_operativas]),
    CALCULATE(
        SUM(disponibilidad[horas_operativas]),
        ALL(disponibilidad[flota])
    )
)
```

Con `flota` en el eje y formato *Porcentaje*:

| Flota | Participación |
|---|---|
| CAT 793F | 48 % |
| KOM 930E | 44 % |
| CAT 797F | 8 % |

La KOM 930E aporta 44 % de las horas, no muy lejos de la CAT 793F (48 %), y tiene 9 de los 21 equipos (43 %). Es decir, el tamaño no explica la caída: lo que explica es que sus equipos trabajan menos de lo programado, sobre todo en abril.

**Lección:** el contexto de filtro es la idea central de DAX. Cada fila de un visual calcula la medida con su propio filtro, y `CALCULATE` con `ALL` te deja salirte de él para comparar contra el todo.
