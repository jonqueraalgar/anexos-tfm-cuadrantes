# Comparativa de soluciones para elaborar cuadrantes de personal

Anexos del TFM sobre la planificación de turnos para una plantilla simulada de cuarenta personas. Se comparan un modelo resuelto con CP-SAT, la búsqueda tabú y NSGA-II. Se hicieron diez intentos por solución en cada uno de los nueve escenarios de cuatro semanas. En cada turno se exigen dos dotaciones de servicios, formadas por dos personas cada una, y un puesto individual de administración.

## Cuadrantes que recibió la persona experta

| Período de 2026 | Vacaciones | Archivos |
| --- | --- | --- |
| 2 de febrero a 1 de marzo | Sin vacaciones | [A, B y C de febrero](cuadrantes/febrero) |
| 4 a 31 de mayo | 13 personas del 11 al 17 de mayo | [A, B y C de mayo](cuadrantes/mayo) |
| 2 a 29 de noviembre | 6 personas del 9 al 15 de noviembre | [A, B y C de noviembre](cuadrantes/noviembre) |

## Código y resultados

- [Cuadernos de Google Colab](cuadernos). Cada cuaderno contiene el código y los 90 registros de una solución. El de CP-SAT incluye el análisis conjunto y el recuento adicional de peticiones por día natural.
- [Código en Python](codigo). Los siete módulos del experimento se han extraído de las celdas que los escriben en Colab. El archivo adicional `distribucion.py` calcula los turnos consecutivos, las desviaciones de horas por persona y las dotaciones completas de mañana, tarde y noche.
- [270 registros originales en ZIP](resultados/270_ejecuciones.zip). Hay un JSON por escenario, semilla y solución. Se incluyen los 244 intentos con cuadrante completo y los 26 que acabaron con puestos vacantes. En [el índice de registros](resultados/indices_registros.csv) se puede localizar la salida de origen por cuaderno, celda y posición. La celda y la salida se cuentan desde uno.
- [Resultados y protocolos](resultados). Las tablas CSV permiten consultar tiempos, cobertura y distribución. Para recalcular las tablas de distribución a partir del ZIP, con Python y NumPy instalados, ejecute `python codigo/distribucion.py` desde la carpeta del repositorio. Los archivos de protocolo recogen las versiones y los parámetros del experimento.
- [Gráficos y esquemas de la memoria](figuras) y [tablas del anexo B](bibliografia), con las búsquedas y la decisión sobre cada una de las 22 publicaciones revisadas.

La cobertura se calcula sobre todos los intentos. Para comparar la calidad solo se toman los 69 pares de escenario y semilla en los que las tres soluciones obtuvieron un cuadrante completo. Cada uno de esos pares aporta tres cuadrantes. La comparación de la persona experta comprende las tres soluciones en tres escenarios concretos.
