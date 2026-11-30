---
title: "El blanco que no es blanco"
hilo: ensayes-bajo-sospecha
order: 1
tool: SQL
engine: sql
area: "Control de calidad (QA/QC)"
level: Básico
minutes: 15
summary: "Una muestra que debería leer cero sale con cobre. ¿Qué laboratorio es?"
escenario: "En la campaña de sondajes de Quebrada Seca, tres laboratorios ensayan las muestras. Entre ellas se insertan blancos: roca estéril que debería leer casi cero cobre. Si un blanco sale con ley, algo contamina el laboratorio. La base tiene las muestras y sus ensayes de cobre (Cu) y molibdeno (Mo)."
mision: "¿Qué laboratorio reporta, en promedio, la mayor ley de cobre en los blancos?"
formato: "Responde con el nombre del laboratorio, por ejemplo LabSur."
files: [muestras.csv, ensayes.csv]
starter: |
  -- Tablas: muestras, ensayes
  SELECT * FROM ensayes LIMIT 5;
hints:
  - "Los blancos son las filas de muestras con tipo = 'blanco'. Sus ensayes están en la tabla ensayes y se unen por id_muestra."
  - "Ojo: ensayes trae cobre y molibdeno. Si no filtras elemento = 'Cu' antes de promediar, mezclas dos metales."
  - "SELECT e.lab, AVG(e.ley) FROM ensayes e JOIN muestras m ON m.id_muestra = e.id_muestra WHERE ... GROUP BY ... ORDER BY ... DESC; completa lo que falta."
answers:
  - cfd141b422860c9d11957529cf8d0e6672b43e7fa21121f25351d36e3075e561
  - 424d77c790a4b4425ea700c95964cc3e415d944ba7e0d82d5d75fc1686043c38
hallazgo: "LabNorte reporta en promedio unos 0.012 %Cu en los blancos; LabSur y LabAndes, cerca de 0.003 %. Un blanco debería leer casi cero, así que algo contamina a LabNorte. Y el promedio sugiere que no ocurre siempre."
---
Se unen las dos tablas, se dejan solo los blancos y el cobre, y se promedia por laboratorio.

```sql
SELECT e.lab,
       ROUND(AVG(e.ley), 4) AS ley_promedio
FROM ensayes e
JOIN muestras m ON m.id_muestra = e.id_muestra
WHERE m.tipo = 'blanco'
  AND e.elemento = 'Cu'
GROUP BY e.lab
ORDER BY ley_promedio DESC;
```

LabNorte queda arriba con cerca de 0.012 %Cu, unas cuatro veces los otros dos. El filtro por elemento importa: sin él se mezclan cobre y molibdeno, el promedio baja y la diferencia se ve menos clara.

**Lección:** un `JOIN` más un `GROUP BY` responde la mayoría de preguntas de control de calidad. Filtra primero lo que no corresponde (aquí, el otro metal) y recién después agrega.
