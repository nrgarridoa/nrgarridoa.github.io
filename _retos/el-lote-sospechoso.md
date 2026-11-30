---
title: "El lote sospechoso"
hilo: ensayes-bajo-sospecha
order: 2
tool: SQL
engine: sql
area: "Control de calidad (QA/QC)"
level: Básico
minutes: 15
summary: "El promedio esconde un problema puntual. Encuentra el lote."
after: el-blanco-que-no-es-blanco
escenario: "LabNorte no contamina siempre: en promedio el problema es leve, así que probablemente es un evento puntual. Los laboratorios entregan los ensayes por lote, y cada lote es una tanda de muestras procesadas juntas. Si un blanco supera 0.05 %Cu, el lote se considera contaminado."
mision: "¿Qué lote tiene blancos por encima de 0.05 %Cu?"
formato: "Responde con el código del lote, por ejemplo L-05."
files: [muestras.csv, ensayes.csv]
starter: |
  -- Tablas: muestras, ensayes
  SELECT lote, lab, COUNT(*) AS ensayes
  FROM ensayes
  GROUP BY lote, lab
  LIMIT 10;
hints:
  - "Vuelve a unir ensayes con muestras y filtra los blancos y el cobre, igual que en el caso anterior."
  - "Ahora agrupa por lote en vez de por laboratorio y quédate con la ley máxima de cada uno: MAX(e.ley)."
  - "Con HAVING MAX(e.ley) > 0.05 dejas solo los lotes que superan el límite. HAVING filtra después de agrupar; WHERE, antes."
answers:
  - eef371d975d2dc773bedcc4ce0d741ecedfc98cbb9283a778519d0e08b18a18e
  - 4523540f1504cd17100c4835e85b7eefd49911580f8efff0599a8f283be6b9e3
hallazgo: "El lote L-17, de LabNorte, tiene tres blancos con 0.13 %Cu como máximo, muy por encima del límite. Ningún otro lote supera 0.05. Todo lo que se ensayó en ese lote queda en duda."
---
Se agrupa por lote y se filtra después de agrupar, con `HAVING`.

```sql
SELECT e.lote,
       e.lab,
       COUNT(*)            AS blancos,
       MAX(e.ley)          AS ley_maxima
FROM ensayes e
JOIN muestras m ON m.id_muestra = e.id_muestra
WHERE m.tipo = 'blanco'
  AND e.elemento = 'Cu'
GROUP BY e.lote, e.lab
HAVING MAX(e.ley) > 0.05;
```

Sale una sola fila: el lote L-17 de LabNorte, con 3 blancos y 0.13 %Cu de máximo. En los otros lotes de LabNorte los blancos leen casi cero, por eso el promedio del laboratorio lo diluía.

**Lección:** `WHERE` filtra filas antes de agrupar y `HAVING` filtra grupos después de agrupar. Cuando la condición es sobre un resultado agregado (un máximo, un promedio, un conteo), va en `HAVING`.
