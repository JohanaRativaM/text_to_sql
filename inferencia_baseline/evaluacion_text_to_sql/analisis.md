# Resultados de la evaluación con el esquema completo

Para medir la exactitud por ejecución en las nueve corridas, comparé las filas de cada predicción con las de su referencia. Utilicé SQLite en Spider y BIRD, y PostgreSQL/PostGIS en Catastro.

## Spider y BIRD

Ejecuté las consultas en SQLite en modo de solo lectura, con límites de 10 segundos y 100.000 filas por consulta. En Spider pude evaluar las 1.034 referencias. En BIRD, dos referencias superaron el límite de filas y otras dos agotaron el tiempo disponible. Por eso calculé la exactitud sobre 1.530 preguntas. Si la referencia pudo ejecutarse y la predicción falló o superó uno de los límites, conté ese caso como incorrecto.

Para comparar los resultados exigí el mismo número de columnas y comparé sus valores por posición. En Spider conservé las repeticiones de filas y exigí también el mismo orden de filas cuando la referencia contenía un `ORDER BY` exterior. En BIRD comparé conjuntos de filas. En la tabla, «Ejecutadas» cuenta las predicciones que terminaron dentro de ambos límites para una referencia evaluable. [Protocolo implementado en el evaluador](evaluar.py)

| Validación | Modelo | Consultas reconocidas por SQLGlot | Ejecutadas | Resultado correcto / referencias evaluables | Exactitud |
| --- | --- | ---: | ---: | ---: | ---: |
| Spider | Qwen Coder | 1.034 | 1.002 | 781 / 1.034 | 75,5 % |
| Spider | Qwen Instruct | 1.031 | 957 | 684 / 1.034 | 66,2 % |
| Spider | Aya Expanse | 1.034 | 950 | 692 / 1.034 | 66,9 % |
| BIRD | Qwen Coder | 1.526 | 1.326 | 498 / 1.530 | 32,5 % |
| BIRD | Qwen Instruct | 1.522 | 1.241 | 384 / 1.530 | 25,1 % |
| BIRD | Aya Expanse | 1.519 | 1.128 | 375 / 1.530 | 24,5 % |

Qwen Coder obtuvo la mayor exactitud por ejecución en ambas particiones. La diferencia entre ejecutar una consulta y responder la pregunta fue especialmente visible en BIRD. De las 1.326 predicciones de Qwen Coder que terminaron de ejecutarse, 498 devolvieron el resultado de referencia y 828 devolvieron filas distintas.

En Spider examiné un caso concreto, la pregunta `SPIDER-dev-00967`, que pide contar cuántos perros recibieron tratamiento. Qwen Coder usó `COUNT(dog_id)` y contó a un perro cada vez que aparecía en la tabla de tratamientos. La referencia usó `COUNT(DISTINCT dog_id)` para contar a cada perro una sola vez. Ambas consultas se ejecutaron correctamente, pero respondieron a preguntas diferentes. [Predicción de Spider](../resultados_inferencia/qwen-coder/spider_validation_5c65acda54825e30/predictions.jsonl) · [Detalle de la evaluación](detalle.csv)

## Catastro

Evalué las predicciones archivadas sobre la base `tunja`. Comprobé que el esquema `unidad_intervencion_18` contenía las 232 tablas, las 1.821 columnas de esas tablas y la vista del catálogo usado para generar SQL. Para cada pregunta ejecuté primero la referencia y luego las predicciones en una misma transacción de solo lectura. Comparé el número de columnas y los valores por posición, conservando filas repetidas. Cuando la referencia ordenaba el resultado, exigí también el mismo orden. Utilicé huellas de las filas calculadas en PostgreSQL y guardé solo los estados de ejecución, los recuentos y los aciertos. [Evaluador de PostgreSQL](catastro_postgres.py)

Las 80 referencias terminaron dentro de los límites de 10 segundos y 100.000 filas. Calculé la exactitud sobre esas mismas 80 preguntas para cada modelo. La columna «Ejecutadas» cuenta las predicciones que devolvieron un resultado en PostgreSQL.

| Modelo | Consultas reconocidas por SQLGlot | Ejecutadas | Aciertos / preguntas | Exactitud |
| --- | ---: | ---: | ---: | ---: |
| Qwen Coder | 76 | 57 | 0 / 80 | 0 % |
| Qwen Instruct | 77 | 28 | 1 / 80 | 1,25 % |
| Aya Expanse | — | 0 | 0 / 80 | 0 % |

Para verificar las 75 predicciones que no se ejecutaron, envié a PostgreSQL las 160 consultas originales de los dos modelos Qwen. El servidor aceptó y ejecutó 85 y rechazó 75 al preparar la sentencia. En 35 casos señaló una columna inexistente, en 17 una función u operador incompatible con los tipos de entrada, en 15 una relación inexistente, en cinco un error de sintaxis y en tres un valor incompatible con el tipo solicitado. PostgreSQL rechazó también las 19 consultas que el evaluador había descartado localmente. Por ejemplo, en la pregunta `CATASTRO-catastro-00005`, Qwen Coder hizo referencia a la columna `e.t_id_predio`, ausente en la relación que el modelo llamó `e`. [Diagnóstico de PostgreSQL por predicción](diagnostico_catastro.csv)

Trece referencias devolvieron cero filas y 67 devolvieron al menos una. La única coincidencia fue la de Qwen Instruct en `CATASTRO-catastro-00070`. Su consulta y la referencia devolvieron cuatro columnas y cero filas, aunque usaban filtros distintos. El criterio de ejecución cuenta esa coincidencia como acierto en los datos consultados. Ninguna predicción reprodujo un resultado de referencia con filas. [Detalle por pregunta](detalle.csv)

En el caso `CATASTRO-catastro-00064`, sobre unidades de construcción, la referencia y los dos modelos Qwen devolvieron diez filas. La referencia solicitaba seis columnas, incluida la geometría. Qwen Coder devolvió la fila completa de la tabla y Qwen Instruct devolvió únicamente el identificador y la planta. Marqué ambas respuestas como incorrectas por la selección de columnas. En el conjunto de 160 predicciones Qwen tampoco hubo coincidencias con el texto normalizado de las referencias. [Consultas originales](../resultados_inferencia/)

En Aya Expanse, la entrada más corta ocupó 30.319 tokens. Ya excedía la ventana de 8.192 antes de reservar los 512 tokens de respuesta. Registré las 80 exclusiones por longitud. El guion indica que no hubo SQL de Aya para analizar.
