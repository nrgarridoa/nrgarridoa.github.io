---
title: "La malla que se come el presupuesto"
hilo: costo-voladura
order: 4
tool: Excel
engine: sheet
area: "Perforación y voladura"
level: Avanzado
minutes: 25
summary: "Arma una tabla resumen por malla y encuentra cuál es la más cara por tonelada."
after: pasarse-de-la-raya
escenario: "Con el costo por voladura (caso 2) y la sospecha sobre una malla (caso 3), el gerente pide la evidencia definitiva: el costo de explosivo por tonelada volada de cada una de las 12 mallas, comparado entre ellas. Necesitas una tabla resumen que se pueda leer de un vistazo."
mision: "¿Qué malla tiene el mayor costo de explosivo por tonelada volada?"
formato: "Arma una tabla con las 12 mallas (M-01 a M-12), su costo total, sus toneladas y el cociente, en columnas libres (por ejemplo desde la columna M). Encuentra la mayor con MAX, INDICE y COINCIDIR. Responde con el código de la malla, por ejemplo M-05."
files: [voladuras.csv, precios.csv]
hints:
  - "Por cada malla necesitas costo total ÷ toneladas totales. Escribe M-01 … M-12 en una columna libre (por ejemplo M2:M13). Usa tu columna de costo del caso 2 (la J, si seguiste las pistas)."
  - "Costo por malla, en N2: =SUMAR.SI($C$2:$C$116;M2;$J$2:$J$116). Toneladas, en O2: =SUMAR.SI($C$2:$C$116;M2;$I$2:$I$116). Cociente, en P2: =N2/O2. Rellena N2:P13 hacia abajo con Ctrl+D."
  - "Para la malla del valor máximo: =INDICE(M2:M13;COINCIDIR(MAX(P2:P13);P2:P13;0)). COINCIDIR busca en qué posición está el máximo, e INDICE devuelve el nombre de la malla en esa posición."
answers:
  - a8274014a4c678f4a2a235d286cfca12c105bec6223eb318a8876aac4f2e1683
hallazgo: "La malla M-12 cuesta 0.53 USD por tonelada volada, un 69 % más que la siguiente (M-09, con 0.31). Desde el 20 de abril usa emulsión y se sobrecarga de explosivo: ahí está el sobrecosto. Con esto el expediente se cierra: el factor de carga se disparó en una sola malla, y el cambio de explosivo encareció cada kilo."
---
Una tabla resumen con tres fórmulas y una búsqueda del máximo.

```text
Malla     Costo (USD)                                      Toneladas                                        USD/t
M-01   N2: =SUMAR.SI($C$2:$C$116; M2; $J$2:$J$116)    O2: =SUMAR.SI($C$2:$C$116; M2; $I$2:$I$116)    P2: =N2/O2
...
```

Las referencias con `$` (`$C$2:$C$116`) quedan fijas al rellenar hacia abajo; la `M2` cambia a `M3`, `M4`… y cada fila resume una malla distinta. Para encontrar la mayor:

```text
=INDICE(M2:M13; COINCIDIR(MAX(P2:P13); P2:P13; 0))      // M-12
```

Resultado aproximado (USD por tonelada): M-12 0.53; M-09 0.31; M-10 0.31; M-11 0.31; las mallas de roca Media rondan 0.20 y las de roca Blanda 0.15.

El mayor costo no está en la malla con más toneladas ni en la roca más dura en general (M-09 a M-11 cuestan lo mismo entre sí): está en la que cambió de explosivo y se sobrecargó.

**Lección:** `SUMAR.SI` con referencias absolutas, un cociente y `INDICE` + `COINCIDIR` forman la base de casi cualquier tabla resumen de Excel. Con ellas se pasa de miles de filas a una conclusión.
