---
title: "Sondajes en duda"
hilo: ensayes-bajo-sospecha
order: 3
numeric: true
tool: SQL
engine: sql
area: "Control de calidad (QA/QC)"
level: Intermedio
minutes: 20
summary: "Un lote contaminado alcanza a muchos sondajes. Cuéntalos."
after: el-lote-sospechoso
escenario: "El geólogo responsable necesita saber qué sondajes están afectados antes de actualizar el modelo de recursos. Los ensayes del lote contaminado no son confiables, y una misma muestra de sondaje aparece en un solo lote."
mision: "¿Cuántos sondajes tienen al menos una muestra ensayada en el lote contaminado?"
formato: "Cuenta solo muestras con tipo = 'normal' (no blancos, estándares ni duplicados) y cuenta cada sondaje una sola vez. Responde con un número."
files: [muestras.csv, ensayes.csv]
starter: |
  -- Tablas: muestras, ensayes
  SELECT m.sondaje, m.desde, m.hasta, e.ley
  FROM muestras m
  JOIN ensayes e ON e.id_muestra = m.id_muestra
  WHERE e.lote = 'L-17' AND e.elemento = 'Cu'
  LIMIT 10;
hints:
  - "Parte de una unión entre muestras y ensayes que deje solo las muestras normales del lote L-17 (con el cobre alcanza)."
  - "Un sondaje tiene muchas muestras; si las cuentas todas, lo cuentas varias veces. COUNT(DISTINCT m.sondaje) cuenta cada sondaje una sola vez."
  - "SELECT COUNT(DISTINCT m.sondaje) FROM muestras m JOIN ensayes e ON ... WHERE m.tipo = 'normal' AND e.lote = 'L-17' AND e.elemento = 'Cu';"
answers:
  - 5f9c4ab08cac7457e9111a30e4664920607ea2c115a1433d7be98e97e64244ca
hallazgo: "26 de los 60 sondajes tienen muestras en el lote L-17. Esas muestras deben reensayarse en otro laboratorio antes de entrar al modelo de recursos; los 34 restantes no se ven afectados."
---
La clave es contar sondajes distintos, no filas.

```sql
SELECT COUNT(DISTINCT m.sondaje) AS sondajes_afectados
FROM muestras m
JOIN ensayes e ON e.id_muestra = m.id_muestra
WHERE m.tipo = 'normal'
  AND e.lote = 'L-17'
  AND e.elemento = 'Cu';
```

El resultado es 26 sondajes de un total de 60. Si se cuentan filas en vez de sondajes distintos, el número sube porque cada sondaje aporta varias muestras al lote. El filtro `tipo = 'normal'` deja fuera los blancos y estándares, que no pertenecen a ningún sondaje.

Para sacar la lista de muestras a reensayar, basta cambiar el `SELECT`:

```sql
SELECT m.sondaje, m.desde, m.hasta
FROM muestras m
JOIN ensayes e ON e.id_muestra = m.id_muestra
WHERE m.tipo = 'normal' AND e.lote = 'L-17' AND e.elemento = 'Cu'
ORDER BY m.sondaje, m.desde;
```

**Lección:** `COUNT(DISTINCT ...)` responde "cuántos de qué", y es la diferencia entre contar filas y contar cosas.
