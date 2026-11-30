---
title: "Pasarse de la raya"
hilo: costo-voladura
order: 3
numeric: true
tool: Excel
engine: sheet
area: "Perforación y voladura"
level: Intermedio
minutes: 15
summary: "El factor de carga tiene un límite. ¿Cuántas voladuras lo superan?"
after: cada-explosivo-su-precio
escenario: "El diseño de voladura fija un factor de carga máximo de 0.5 kg de explosivo por tonelada. Por encima de ese valor se está sobrecargando, lo que es más caro y además fragmenta la roca de forma innecesaria. Quieres saber cuántas voladuras del trimestre se pasaron."
mision: "¿Cuántas voladuras están sobrecargadas, es decir, con un factor de carga mayor a 0.5?"
formato: "El factor de carga de cada voladura es kg_explosivo ÷ toneladas. Crea una columna con ese cálculo, rellénala hacia abajo y cuenta. Responde con el número."
files: [voladuras.csv, precios.csv]
hints:
  - "Necesitas el factor de cada voladura en una columna libre (por ejemplo la K): kg_explosivo (H) dividido entre toneladas (I)."
  - "En K2: =H2/I2. Selecciona K2:K116 y pulsa Ctrl+D. Verás valores entre 0.28 y 0.65 aproximadamente."
  - "Cuenta cuántos superan 0.5: =CONTAR.SI(K2:K116;\">0.5\"). El criterio va entre comillas, con el operador dentro."
answers:
  - 9400f1b21cb527d7fa3d3eabba93557a18ebe7a2ca4e471cfe5e4c5b4ca7f767
hallazgo: "19 voladuras superan 0.5 kg/t. Todas son de la malla M-12 y todas son desde el 20 de abril, justo cuando esa malla empezó a usar emulsión. En las demás mallas el factor de carga está dentro del límite."
---
Primero una columna con el factor; luego, contar los que pasan el límite.

```text
K2:  =H2/I2                      // se rellena hasta K116
     =CONTAR.SI(K2:K116; ">0.5")      // 19
```

`CONTAR.SI` cuenta las celdas que cumplen un criterio. Los criterios con operador (`">0.5"`, `"<=100"`, `"<>Dura"`) se escriben como texto, entre comillas.

También se puede contar sin columna auxiliar con `=SUMAPRODUCTO(...)`, pero la columna auxiliar es más clara y deja a la vista cuáles son las voladuras problema: al ordenarla, las 19 aparecen arriba.

Al mirar las filas que superan el límite se ve el patrón: todas son de la malla M-12 y de fechas posteriores al 20 de abril.

**Lección:** una columna auxiliar convierte un cálculo repetido en algo que se puede filtrar, contar y revisar. Rellenar hacia abajo con referencias relativas es lo que hace que una sola fórmula sirva para toda la tabla.
