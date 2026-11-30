---
title: "El mes negro"
hilo: indicador-engana
order: 3
tool: Power BI
engine: bi
area: "Mantenimiento y confiabilidad"
level: Intermedio
minutes: 20
summary: "Una flota, seis meses y una caída. Encuentra cuándo ocurrió."
after: la-flota-que-arrastra
escenario: "Mantenimiento acepta que la flota KOM 930E tiene un problema, pero dice que es de todo el semestre y que no hay nada que investigar. Tú sospechas que hay un mes en el que la disponibilidad cae de forma puntual, y para eso necesitas ver solo esa flota mes a mes."
mision: "¿En qué mes cae más la disponibilidad real de la flota KOM 930E?"
formato: "Filtra la flota KOM 930E, usa el mes como eje y la razón de sumas como medida. Responde con el mes, por ejemplo Ene."
files: [disponibilidad.csv]
hints:
  - "En Segmentaciones, agrega el campo flota y selecciona solo KOM 930E."
  - "Pon mes como eje y deja la medida en Razón de sumas (horas_operativas ÷ horas_programadas)."
  - "Un gráfico de líneas deja ver el salto de un vistazo. Busca el valor más bajo de la serie."
answers:
  - 78dba6d45c31d8d074048e18d487949936789701988b741097bf7c632a673ee0
  - d6c025ab876840151b08da4486c16274933e12de0d1ca1e7966f8a17b8545aef
hallazgo: "En abril la disponibilidad real de la KOM 930E cae a 81 %, contra 88 % en los demás meses. No es un problema de todo el semestre: es un evento de abril, y Mantenimiento debe revisar qué pasó ese mes (paradas correctivas, repuestos, un lote de fallas)."
---
Un filtro y un eje temporal convierten un número en una historia.

**Configuración del visual:** segmentación `flota` = KOM 930E; eje `mes`; medida *Razón de sumas* (`horas_operativas` ÷ `horas_programadas`); gráfico de líneas.

| Mes | Ene | Feb | Mar | Abr | May | Jun |
|---|---|---|---|---|---|---|
| Disponibilidad real | 88 % | 89 % | 88 % | **81 %** | 89 % | 88 % |

El resto del semestre está parejo cerca de 88 %. Abril cae unos siete puntos, algo que el promedio del semestre (87 %) escondía por completo.

**Lección:** un promedio del periodo completo borra los eventos puntuales. Para encontrarlos, abre la serie por tiempo y filtra el grupo que importa.
