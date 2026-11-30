---
title: "La flota que arrastra"
hilo: indicador-engana
order: 2
tool: Power BI
engine: bi
area: "Mantenimiento y confiabilidad"
level: Básico
minutes: 15
summary: "Con la medida bien hecha, ¿qué flota está realmente por debajo?"
after: el-promedio-que-miente
escenario: "Ya tienes la medida correcta: 90 % para toda la flota. El proveedor, sin embargo, pide un plan para la flota que de verdad se queda corta. El tablero antiguo señalaba a una flota por su promedio simple, pero tú sabes que ese promedio engaña. Hay tres flotas: CAT 793F, KOM 930E y CAT 797F."
mision: "¿Qué flota tiene la menor disponibilidad real?"
formato: "Usa tu medida de disponibilidad (horas operativas ÷ horas programadas) agrupada por flota. Responde con el nombre de la flota, por ejemplo CAT 793F."
files: [disponibilidad.csv]
hints:
  - "Arrastra flota a Eje y tu medida Disponibilidad a Valores. Si no la ves en Medidas, créala: DIVIDE(SUM(disponibilidad[horas_operativas]), SUM(disponibilidad[horas_programadas]))."
  - "Para ver la trampa, arrastra también disponibilidad_pct a Valores con Promedio y cambia a Tabla: las dos columnas no dicen lo mismo."
  - "Ordena de menor a mayor y lee la primera fila, o mira el valor de cada barra."
answers:
  - 197d85a2c1f12a51c38093aed22b49bcd543489a6dc6f532f5d76440f99f2f36
  - f3ed26b0bf5802c1cc53ea010d34adcc93938e55c33d2173bd1280d3d057de34
hallazgo: "La flota KOM 930E es la de menor disponibilidad real, con cerca de 87 %. Con el promedio simple parecería que la peor es la CAT 797F (cerca de 62 %), pero esa cifra sale de pocos equipos en overhaul; con la medida correcta la CAT 797F está en 91 %. El problema real es la flota KOM 930E, y conviene mirarla mes a mes."
---
Con `flota` en el eje, la medida decide el resultado.

| Flota | Promedio simple de disponibilidad_pct | Medida Disponibilidad |
|---|---|---|
| CAT 793F | 93 % | 93 % |
| KOM 930E | 87 % | 87 % |
| CAT 797F | 62 % | 91 % |

Con el promedio simple la flota CAT 797F parece un desastre, porque tres de sus equipos pasaron meses en overhaul con pocas horas programadas y disponibilidad muy baja. Con la medida correcta esas filas pesan casi nada y la flota queda en 91 %. La KOM 930E, en cambio, está pareja en todos sus equipos, y es la que de verdad se queda corta.

**Lección:** el indicador que eliges puede cambiar a quién señalas. Antes de pedirle un plan a alguien, comprueba que la métrica pesa las cosas como corresponde.
