---
title: "Cada explosivo, su precio"
hilo: costo-voladura
order: 2
numeric: true
tool: Excel
engine: sheet
area: "Perforación y voladura"
level: Básico
minutes: 15
summary: "Trae el precio de cada explosivo a cada voladura y calcula cuánto costó el trimestre."
after: la-roca-que-mas-pesa
escenario: "Ya sabes cuánta roca dura se voló. Ahora hay que ponerle precio. En la hoja precios tienes el costo por kilogramo de cada explosivo (ANFO, Heavy ANFO y Emulsión), y en la hoja voladuras cada fila dice qué explosivo se usó y cuántos kg. Necesitas el costo de cada voladura y el total."
mision: "¿Cuál fue el costo total de explosivo del trimestre, en dólares?"
formato: "Trae el precio con BUSCARV (o BUSCARX, o INDICE y COINCIDIR) en una columna nueva de la hoja voladuras, multiplícalo por los kg y suma. Responde en dólares, redondeado al entero."
files: [voladuras.csv, precios.csv]
hints:
  - "Los precios están en la hoja precios. Necesitas, para cada voladura, el precio de su explosivo: una búsqueda. Hazla en una columna libre de voladuras (por ejemplo la J), con el costo de cada voladura."
  - "En J2: =H2*BUSCARV(E2;precios!$A$2:$B$4;2;FALSO). Selecciona J2:J116 y pulsa Ctrl+D para rellenar hacia abajo. Ojo con los signos $: fijan la tabla de precios; sin ellos, al rellenar, la tabla «baja» con cada fila y la búsqueda falla (#N/A)."
  - "Después suma la columna: =SUMA(J2:J116). Redondea el resultado al entero. En esa columna J se queda el costo de cada voladura; la vas a necesitar en el último caso."
answers:
  - f36db3b50d41f5f2bf04d91fd13d187ef17547358ba33db90024c828305632dd
hallazgo: "El explosivo costó USD 1 250 821 en el trimestre. La emulsión, que solo se usó en una malla, es el 16 % de las toneladas y el 35 % del costo. Algo ahí cuesta más de lo normal."
---
Una búsqueda por voladura y una suma al final.

```text
J2:  =H2*BUSCARV(E2; precios!$A$2:$B$4; 2; FALSO)
```

`BUSCARV` toma el nombre del explosivo (E2), lo busca en la primera columna del rango `precios!$A$2:$B$4` y devuelve lo que hay en su columna 2 (el precio). Los `$` de `precios!$A$2:$B$4` fijan la tabla: al rellenar hacia abajo, E2 pasa a E3, E4… (cada voladura busca su explosivo) pero la tabla de precios no se mueve. Sin los `$`, la tabla también bajaría una fila con cada fila rellenada y las búsquedas darían `#N/A`. El `FALSO` final pide coincidencia exacta; sin él, Excel supone que la lista está ordenada y puede devolver un precio equivocado sin avisar. Multiplicado por los kg (H2), da el costo de esa voladura.

Se rellena hacia abajo con Ctrl+D y se suma:

```text
=SUMA(J2:J116)        // 1 250 821 USD
```

Equivalentes: `=BUSCARX(E2; precios!$A$2:$A$4; precios!$B$2:$B$4)` o `=INDICE(precios!$B$2:$B$4; COINCIDIR(E2; precios!$A$2:$A$4; 0))`.

La emulsión tiene el precio más alto (0.92 USD/kg contra 0.55 del ANFO) y solo aparece en una malla. Esa malla aporta el 35 % del costo con apenas el 16 % de las toneladas.

**Lección:** las búsquedas (`BUSCARV` y sus parientes) evitan escribir precios a mano, y una tabla de precios en una hoja aparte hace que cambiar un precio actualice todo el cálculo. Pero al rellenar hacia abajo, lo que debe quedarse quieto (la tabla de búsqueda) se fija con `$`.
