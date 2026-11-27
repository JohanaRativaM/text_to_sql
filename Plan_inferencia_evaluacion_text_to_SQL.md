# Plan de inferencia y evaluación para Text-to-SQL

**Responsable:** Eduards Alexis Mendez Chipatecua  
**Fecha:** 26 de noviembre de 2026  
**Estado:** plan de implementación; no se han ejecutado modelos ni obtenido métricas en esta revisión.  
**Base revisada:** propuesta `Proyecto-01-NLP-Version2 (1).pdf`, especialmente §§9.2–9.5, y repositorio [JohanaRativaM/text_to_sql](https://github.com/JohanaRativaM/text_to_sql), commit `e4620c25f393bf49e8f096bc641061df040c9fb6`.

## 1. Decisión y objetivo

Empezar por inferencia y evaluación es el camino adecuado: permite establecer una línea base reproducible antes de entrenar y reutilizar después el mismo evaluador. La primera pregunta experimental será: **¿qué tan bien genera SQL un modelo preentrenado cuando recibe la pregunta y el esquema completo?**

Inferencia significa producir SQL sin actualizar los pesos. Evaluación significa comparar esa predicción con la referencia, preferiblemente ejecutando ambas consultas. Entrenamiento significa actualizar parámetros usando ejemplos supervisados. Ejecutar inferencia sobre ejemplos de `train` no entrena el modelo.

El proyecto propone entrenar principalmente un **schema linker con mBERT**, para relevancia y roles. El generador autorregresivo es otro componente. Su posible adaptación mediante LoRA/QLoRA aparece como una etapa posterior; no es un requisito para obtener la primera línea base ni debe confundirse con entrenar mBERT.

## 2. Qué existe y qué falta

Hallazgos de inspección del código y reportes versionados; no equivalen a haber reproducido todo el preprocesamiento.

| Componente | Estado observado | Acción |
|---|---|---|
| Datos originales | JSON de Spider/BIRD, Excel de Catastro y dump SQL presentes | Reutilizar los cargadores existentes |
| Dataset maestro | `src/data_loader.py` implementa `build_master_dataset()` | Obtener o regenerar `data/processed/master_dataset.parquet` |
| Catálogo de esquemas | `src/schema_parser.py` implementa `build_schema_catalog()` | Obtener o regenerar `data/processed/schemas.json` |
| Archivos procesados | `data/` está excluido por `.gitignore`; no está en el checkout | Clonar no basta para disponer de esos archivos |
| Etiquetas de schema linking | Hay anotador, constructor y reportes de validación | Regenerarlas para B y para entrenar; A no las necesita |
| Corpus del generador | `dataset_builder.py` deja formato y muestras; construcción completa pendiente | Construir una entrada por pregunta a partir del maestro |
| Bases Spider/BIRD | No se encontraron archivos `.sqlite` en el repositorio | Descargar bases compatibles con los JSON y registrar su versión |
| Catastro | Dump PostgreSQL con tipos geométricos y datos | Preparar PostgreSQL/PostGIS para evaluar ejecución posteriormente |

**Atención a `build_generator_example()`:** selecciona tablas y roles a partir de anotaciones derivadas del SQL gold. Corresponde al escenario B (oráculo), no al baseline A. Aunque no copie literalmente la respuesta al prompt, ya incorpora información obtenida de ella. Además, conserva todas las columnas de las tablas elegidas; no implementa una poda estricta de columnas. Esa política debe quedar documentada antes de comparar B y C.

Los reportes señalan 1 pregunta de Spider y 349 de BIRD pendientes de revisión manual de anotaciones. Esto no demuestra por sí mismo que sus consultas gold sean incorrectas: puede ser una limitación del parser. No excluir automáticamente esos casos de A; B necesita etiquetas verificadas. Para comparar A/B/C, publicar también resultados sobre el mismo conjunto de ejemplos elegibles y su cobertura.

## 3. Uso de las particiones

Distribución registrada en `outputs/quality_reports/partition_distribution.csv`:

| Fuente | Partición del proyecto | Preguntas | Bases | Uso |
|---|---|---:|---:|---|
| Spider | train | 7.000 | 140 | Depuración y futuro entrenamiento |
| Spider | validation | 1.034 | 20 | Desarrollo y resultados iniciales |
| BIRD | train | 7.996 | 55 | Futuro entrenamiento |
| BIRD | validation | 1.534 | 11 | Desarrollo y comparación posterior |
| BIRD | test | 1.432 | 14 | Prueba interna reservada |
| Catastro | test_transfer | 80 | 1 | Evaluación final de transferencia |

BIRD `test` es una reserva interna de bases completas tomada del train original con semilla 42; **no es el test oficial de BIRD**. Conservar `bird_db_split.json`: el código prioriza una partición persistida si ya existe. No reconstruir otra división al azar por filas ni entrenar sobre todo el train original ignorando esa reserva.

Spider `dev` se utiliza como `validation`. Aunque hay archivos Spider `test` en `raw/`, el constructor actual los excluye; no presentarlos como una evaluación ya integrada. Si se necesita una prueba final independiente de Spider, debe establecerse su protocolo antes de consultarla.

El SQL gold se utiliza solo como objetivo de entrenamiento, referencia del evaluador o insumo explícito del oráculo B. No entra al prompt de A ni C. Los ejemplos few-shot, si se agregan en otro experimento, deben provenir exclusivamente de train.

**Primera secuencia:** 10–20 preguntas de train para comprobar el funcionamiento; 100 preguntas de validation con IDs fijos y semilla 42 para desarrollo; después las 1.034 preguntas de Spider validation. No hace falta generar todo train ahora. Los resultados de validation son resultados de desarrollo, porque se usarán para decidir modelo y prompt.

Catastro queda reservado: no usar sus errores para elegir modelo, prompt o umbral y luego afirmar transferencia sin adaptación. Se puede preparar infraestructura y revisar estructura sin optimizar sobre sus respuestas.

## 4. Experimentos que debe admitir el pipeline

| Escenario | Entrada al generador | Procedencia de selección y roles | Momento |
|---|---|---|---|
| A: baseline | Pregunta + esquema completo + dialecto | Sin selección basada en etiquetas | Primero |
| B: oráculo | Pregunta + esquema enfocado + elementos y roles gold + dialecto | Anotaciones de referencia verificadas | Después de A |
| C: sistema completo | Pregunta + esquema enfocado + elementos y roles predichos + dialecto | mBERT entrenado en train | Después del entrenamiento |

B es una condición diagnóstica privilegiada, no una predicción utilizable en producción ni una garantía matemática de techo de rendimiento. Comparar B con A ayuda a estimar si una selección correcta podría beneficiar al generador; C mide el sistema real.

Mantener iguales entre A/B/C el checkpoint del generador, cuantización, instrucciones comunes, política de evidencia, decodificación y conjunto de evaluación. Cambiar únicamente la información de esquema prevista por cada escenario. Aplicar a B/C la misma política de preservación de claves, relaciones y tablas puente. Si se agrega una expansión automática por claves foráneas, registrarla como parte del método.

En BIRD, fijar `use_evidence=true` o `false` y conservarlo en toda comparación. La evidencia proporcionada por el dataset es una entrada permitida bajo ese protocolo; no confundirla con los roles extraídos de la respuesta.

## 5. Contrato de datos y módulos

La unidad de inferencia es **una pregunta**, identificada por `example_id`. Los JSONL de relevancia contienen una fila por elemento candidato y no deben alimentarse directamente al generador: repetirían cada pregunta muchas veces.

| Dato | Destino |
|---|---|
| `example_id`, `source`, `split`, `db_id`, `schema_id` | Trazabilidad y unión de resultados |
| `question`, `dialect`, esquema, evidencia opcional | Constructor del prompt |
| `sql_gold` | Evaluador separado |
| `schema_id` → archivo SQLite o conexión PostgreSQL | Ejecutor de consultas |
| Elementos/roles gold o predichos | Solo escenarios B/C, respectivamente |

Reutilizar las claves de esquema con prefijo de fuente, como `SPIDER:concert_singer`, para evitar colisiones entre datasets. Serializar nombres originales de tablas y columnas, tipos, claves primarias y foráneas. El serializador compacto existente necesita complementarse con relaciones y claves: no asumir que toda esa información está incluida en su cadena de texto.

Estructura propuesta dentro de `proyecto_jarm/` —archivos por implementar—:

| Ruta | Responsabilidad |
|---|---|
| `notebooks/05_inferencia_baseline.ipynb` | Preparación del entorno y ejecución en Colab/Kaggle |
| `src/inference_data.py` | Leer maestro y catálogo; seleccionar partición e IDs |
| `src/prompt_builder.py` | Construir A/B/C sin mezclar referencias con entradas |
| `src/generator.py` | Cargar modelo y producir únicamente los tokens nuevos |
| `src/sql_executor.py` | Ejecutar SQLite y, después, PostgreSQL |
| `src/evaluation.py` | Métricas, estados de error y reporte por ejemplo |
| `configs/baseline_spider.yaml` | Modelo, prompt, generación, partición y rutas |
| `outputs/inference/<run_id>/` | Configuración, predicciones, métricas e inspección de errores |

El notebook debe llamar a módulos reutilizables. No necesita una API web ni un servidor para este primer objetivo.

## 6. Modelo y ejecución en Colab/Kaggle

Propuesta principal: **`Qwen/Qwen2.5-Coder-7B-Instruct` con pesos a 4 bits**, coherente con los candidatos del documento. Como alternativa para depurar con menor consumo: `Qwen/Qwen2.5-Coder-1.5B-Instruct`. Si cambia el tamaño, tratarlo como otro experimento y conservar su identificador; no mezclar sus resultados.

Esta elección es una recomendación práctica, no evidencia de que sea el mejor modelo para Catastro en español. La capacidad de transferencia debe medirse con el protocolo reservado. Una comparación futura con Qwen2.5-7B-Instruct puede seguir la propuesta, eligiendo la configuración mediante validation de Spider/BIRD.

Configuración inicial propuesta:

| Parámetro | Valor o política |
|---|---|
| Escenario | A, zero-shot, sin ejemplos demostrativos |
| Cuantización del 7B | 4 bits con bitsandbytes |
| Precisión de cálculo | FP16; BF16 únicamente si la GPU lo soporta |
| Batch | 1 inicialmente |
| Decodificación | `do_sample=false`, `num_beams=1` |
| Límite de salida | `max_new_tokens=512` como punto de partida a revisar en validation |
| Modo | `model.eval()` y `torch.inference_mode()` |
| Prompt | Plantilla de chat oficial del tokenizer; exigir solo SQL del dialecto indicado |
| Recuperación | Guardado incremental por `example_id` y reanudación dentro de la misma configuración |

Cuantizar para inferencia no es QLoRA: QLoRA implica además entrenar adaptadores. No se actualizan pesos en esta fase.

Como cálculo orientativo, 7.000 millones de parámetros a 4 bits representan unos 3,5 GB decimales de pesos; **esto no es la VRAM total**. Hay metadatos, componentes en mayor precisión, activaciones, caché KV y memoria de ejecución. Una GPU de unos 16 GB es un objetivo razonable para probar con batch 1, pero debe verificarse con prompts reales; no se promete que cualquier esquema quepa.

Registrar GPU y VRAM asignadas al iniciar cada sesión. Colab no garantiza un modelo fijo de GPU. En cualquiera de las plataformas, conservar resultados fuera del almacenamiento temporal antes de terminar. No asumir que disponer de dos GPUs permite sumar su memoria sin configurar distribución.

Medir tokens antes de generar. El esquema de Catastro tiene 232 tablas y 1.821 columnas según el reporte: el contexto puede ser un problema incluso con cuantización. Nunca truncar silenciosamente el esquema completo y seguir llamando al experimento A. Registrar `context_overflow`, reportar cobertura y, si hace falta, definir otro experimento con política explícita de selección.

## 7. Evaluación y resultados a conservar

**Métrica principal:** Execution Accuracy (EX), coincidencia entre el resultado del SQL predicho y el gold sobre la misma base. No basta con que el SQL compile o se ejecute. Tampoco es suficiente comparar cadenas: consultas distintas pueden responder lo mismo.

Registrar separadamente:

1. Porcentaje que pasa el parser del dialecto. Un parser externo no garantiza validez en el motor.
2. Porcentaje de consultas ejecutables en la base correcta.
3. EX sobre el conjunto evaluable definido previamente.
4. Coincidencia textual normalizada como diagnóstico secundario, sin llamarla Exact Set Match oficial.
5. Latencia, tokens de entrada/salida, VRAM máxima y causas de fallo.

Siempre informar `N_total`, bases disponibles, gold ejecutables, `N_evaluable` y exclusiones con motivo. Dentro de `N_evaluable`, las salidas vacías, SQL inválido, timeout del modelo/consulta y desbordamiento de contexto cuentan como fallo del sistema; no calcular EX solo entre sus éxitos. Las bases ausentes o referencias imposibles de ejecutar son incidencias de infraestructura/datos: reportarlas separadamente, sin ocultarlas ni atribuirlas al modelo.

Si aún faltan las bases, se puede avanzar con generación y diagnóstico sintáctico, pero **EX queda pendiente**, no vale cero ni puede estimarse comparando texto. No crear bases vacías para reportar EX: dos consultas incorrectamente equivalentes sobre tablas vacías pueden producir un éxito engañoso.

Para Spider, preferir las herramientas públicas de evaluación y guardar su commit y opciones. Distinguir EX sobre una sola base de Test Suite Accuracy sobre varias instancias. No usar `--plug_value` en el resultado principal: este generador debe producir sus propios valores. Registrar también el tratamiento de `DISTINCT`. Para BIRD, usar su evaluador correspondiente o declarar claramente cualquier métrica local.

Si se implementa un comparador local, definir orden cuando exista `ORDER BY`, multiplicidad de filas, valores NULL, correspondencia de columnas y tolerancia numérica. No convertir siempre filas a un conjunto: puede borrar duplicados semánticamente relevantes.

Ejecutar consultas con permisos de lectura y tiempo límite. SQLite para Spider/BIRD; PostgreSQL con las extensiones necesarias para Catastro. No transformar Catastro automáticamente a SQLite, pues cambia el dialecto y puede alterar funciones espaciales.

Guardar por ejemplo: IDs, pregunta, escenario, prompt o hash con plantilla recuperable, SQL gold, salida cruda, SQL extraído, estado de generación, error de ejecución, equivalencia, tokens y tiempos. Extraer solo tokens nuevos y retirar únicamente envolturas como bloques Markdown; no reparar predicciones usando el gold. Un mecanismo de reparación sería otro experimento.

Guardar por ejecución: commit del código/datos, hashes de archivos e IDs de evaluación, revisión exacta del modelo/tokenizer, versiones de librerías, GPU, cuantización, semilla, parámetros y fecha. Presentar métricas separadas por dataset y partición; nunca una única cifra mezclando train y validation.

## 8. Hitos y criterios de aceptación

| Hito | Trabajo | Evidencia para darlo por terminado |
|---|---|---|
| 0. Preparación | Obtener/regenerar maestro y catálogo; montar bases Spider | IDs únicos, esquemas resueltos, sin bases compartidas train/validation, gold ejecutable en muestra |
| 1. Prueba funcional | 10–20 ejemplos de train con escenario A | SQL y errores registrados; gold ausente del prompt; ejecución completa |
| 2. Piloto | 100 IDs fijos de Spider validation | Predicciones reanudables, métricas y revisión de 10–20 errores |
| 3. Baseline | Congelar configuración y ejecutar Spider validation completo | Reporte sobre las 1.034 preguntas, o exclusiones explícitas con cobertura |
| 4. Oráculo | Incorporar B con anotaciones verificadas | Comparación A/B sobre IDs comunes y misma configuración |
| 5. Entrenamiento | Entrenar relevancia y roles de mBERT; elegir umbrales en validation | Recall/precision/F1 del linker y checkpoint seleccionado sin usar test |
| 6. Sistema completo | Incorporar C | Comparación A/B/C y análisis del efecto de omisiones del linker |
| 7. Extensión y cierre | BIRD; prueba interna reservada; Catastro con PostgreSQL/PostGIS | Resultados separados y declaración de transferencia/limitaciones |

En el entrenamiento posterior, conservar el orden de los siete roles implementados: `SELECT`, `WHERE`, `JOIN`, `FROM`, `GROUP_BY`, `HAVING`, `ORDER_BY`. No asumir seis por la enumeración abreviada de una sección del documento. Tratar explícitamente el límite de contexto de mBERT al representar esquemas extensos.

El primer entregable de Eduards será un notebook de inferencia y evaluación reproducible para Spider, acompañado de configuración, predicciones y un reporte de errores. Una métrica baja no invalida el pipeline: aporta la referencia necesaria para estudiar las mejoras de schema linking.

## 9. Fuentes y alcance de la revisión

- Propuesta adjunta, §§9.1–9.5: entrenamiento del linker, candidatos generativos y experimentos A/B/C.
- [Código del repositorio en la revisión inspeccionada](https://github.com/JohanaRativaM/text_to_sql/tree/e4620c25f393bf49e8f096bc641061df040c9fb6/proyecto_jarm): `src/config.py`, `data_loader.py`, `dataset_builder.py`, notebooks y reportes de calidad/estadística.
- [Ficha de Qwen2.5-Coder-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct) y [variante 1.5B](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct).
- [Transformers: bitsandbytes](https://huggingface.co/docs/transformers/main/quantization/bitsandbytes): carga cuantizada y compatibilidad.
- [Evaluador Test Suite SQL](https://github.com/taoyds/test-suite-sql-eval): métricas y opciones de evaluación de Spider.
- [Preguntas frecuentes de Colab](https://research.google.com/colaboratory/faq.html): disponibilidad variable de recursos.

No se modificó el repositorio remoto, no se ejecutó el preprocesamiento completo, no se restauró Catastro y no se midió rendimiento de GPU. Las cifras de particiones y anotaciones proceden de los reportes existentes; los conteos de Spider train/dev también se comprobaron directamente en los JSON.
