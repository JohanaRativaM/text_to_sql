# Metodología de inferencia Text-to-SQL con el esquema completo

Comparé Qwen Coder, Qwen Instruct y Aya Expanse con las mismas 2.648 preguntas para estudiar su capacidad de generar SQL a partir del esquema completo de cada base. Evalué la exactitud por ejecución comparando el resultado de cada consulta con el de su referencia. Evalué Spider y BIRD en SQLite y la transferencia a Catastro en PostgreSQL/PostGIS. [Análisis de los resultados](evaluacion_text_to_sql/analisis.md)

## Preparación de las preguntas y del esquema

Utilicé todas las preguntas de las tres particiones. Las ordené por su identificador (`example_id`) y asocié cada una con el esquema de su base mediante `schema_id`. De esta forma, los tres modelos recibieron las mismas preguntas en el mismo orden. [Conjunto de preguntas](master_dataset.parquet) · [Catálogo de esquemas](schemas.json)

| Fuente | Partición | Preguntas por modelo | Bases | Dialecto solicitado |
| --- | --- | ---: | ---: | --- |
| Spider | `validation` | 1.034 | 20 | SQLite |
| BIRD | `validation` | 1.534 | 11 | SQLite |
| Catastro | `test_transfer` | 80 | 1 | PostgreSQL con PostGIS |

Para Spider y BIRD usé las sentencias de definición de tablas (DDL) del catálogo, reconstruidas a partir de los metadatos de cada base. Para Catastro representé las 232 tablas con sus columnas y tipos, indiqué las claves primarias y foráneas e incluí la definición de la vista. Todas las preguntas sobre una misma base recibieron la misma descripción del esquema.

En el mensaje de sistema pedí como única respuesta una consulta SQL de solo lectura. En el mensaje de usuario especifiqué el dialecto, incluí el esquema y, al final, la pregunta original. Reservé la consulta de referencia para la evaluación y omití las pistas adicionales que proporciona BIRD. Apliqué la plantilla de conversación de cada modelo con su propio tokenizador, el indicador de inicio de respuesta y un valor fijo de `date_string`. [Construcción de los mensajes de entrada](src/baseline_inference.py)

## Modelos y generación

Ejecuté los modelos de forma secuencial en una GPU NVIDIA GB10 con capacidad de cómputo 12.1. El entorno fue Linux aarch64 con Python 3.11.18, PyTorch `2.15.0+cu132` y CUDA 13.2. Para cada modelo fijé la revisión de los pesos y del tokenizador mediante el identificador del repositorio y la huella de la versión utilizada. Completé Spider, BIRD y Catastro en ese orden antes de pasar al modelo siguiente. [Registro de ejecución](registros/esquema_completo/inferencia_secuencial_20261126_220307.log) · [Revisiones de los modelos](modelos.json)

| Orden | Alias en el código | Modelo en Hugging Face | Ventana de contexto (tokens) |
| ---: | --- | --- | ---: |
| 1 | `qwen-coder` | `Qwen/Qwen2.5-Coder-7B-Instruct` | 32.768 |
| 2 | `qwen-instruct` | `Qwen/Qwen2.5-7B-Instruct` | 32.768 |
| 3 | `aya-expanse` | `CohereLabs/aya-expanse-8b` | 8.192 |

Cargué los pesos en precisión BF16 y utilicé la atención por producto escalar escalado (SDPA) de PyTorch. Procesé una pregunta por lote y seleccioné en cada paso el token de mayor probabilidad (`do_sample=False`, `num_beams=1`). Conservé la entrada completa y reservé 512 tokens para generar la respuesta. Si la suma superaba la ventana del modelo, registré la longitud de la entrada y marqué la pregunta como excluida (`excluded_context_length`). [Código de inferencia](inferir.py)

## Registro y evaluación de las predicciones

Conservé 7.944 registros, uno por pregunta y modelo, distribuidos en las nueve combinaciones de modelo y partición. Cada archivo `predictions.jsonl` vincula el identificador de la pregunta con su estado, la longitud de la entrada y, cuando hubo generación, la respuesta original, el SQL extraído, los tokens de salida y el tiempo empleado. Para extraer el SQL retiré los espacios exteriores y los delimitadores de Markdown cuando encerraban la respuesta completa. [Predicciones originales](resultados_inferencia/)

Documenté cada ejecución en un archivo `manifest.json`. Allí registré las preguntas seleccionadas, la versión del modelo, el entorno y los parámetros de generación. También incluí las huellas SHA-256 del programa de inferencia, del módulo que construye los mensajes de entrada, de las preguntas seleccionadas con sus metadatos y de los esquemas utilizados. [Manifiesto de Qwen Coder en Spider](resultados_inferencia/qwen-coder/spider_validation_5c65acda54825e30/manifest.json)

En Spider y BIRD ejecuté primero la consulta de referencia. Cuando terminó dentro de los límites de tiempo y de filas, ejecuté la predicción en la misma base SQLite y comparé los resultados. En Catastro conservé la evaluación sintáctica con SQLGlot y medí además la exactitud por ejecución sobre los datos de la base `tunja`, en el esquema `unidad_intervencion_18`. [Métricas por modelo y partición](evaluacion_text_to_sql/metricas.csv) · [Detalle por pregunta](evaluacion_text_to_sql/detalle.csv) · [Cuaderno de análisis](notebooks/analisis/resultados_inferencia.ipynb)

Para cada pregunta de Catastro utilicé una transacción de solo lectura con aislamiento `REPEATABLE READ`. Así, la referencia y las predicciones de los modelos observaron la misma versión de los datos. Establecí un límite de 10 segundos por sentencia y admití hasta 100.000 filas por consulta. Calculé la exactitud sobre las preguntas cuya referencia terminó dentro de ambos límites. Una predicción ausente, rechazada o fallida contó como incorrecta para una referencia evaluable.

Comparé el número de columnas y los valores por posición. PostgreSQL calculó una huella SHA-256 por fila con una sal aleatoria propia de la ejecución. Comparé las huellas con sus repeticiones y exigí el mismo orden de filas cuando la referencia incluía un `ORDER BY` exterior. La comparación se hizo sin transferir ni guardar los valores catastrales devueltos por las consultas. La coincidencia se refiere a los datos presentes en esa instancia durante la evaluación.

## Apéndice de reproducción

El directorio de trabajo para la reproducción es `inferencia/`. Los comandos de generación y evaluación documentados en este apéndice guardan sus resultados en `pruebas_inferencia/`.

### Verificación de los datos en CPU

La opción `--plan` comprueba en CPU la selección de las preguntas y la disponibilidad de los esquemas. Con los datos del repositorio, los recuentos son 1.034 preguntas para Spider, 1.534 para BIRD y 80 para Catastro.

```sh
python -m pip install "numpy==2.2.6" "pandas==2.3.3" "pyarrow==22.0.0" "sqlglot==30.29.0"
python inferir.py --model all --dataset all --plan
```

### Generación en GPU

La instalación indicada corresponde al entorno de referencia con Linux aarch64, Python 3.11 y un controlador compatible con CUDA 13.2. En otras plataformas, la distribución de PyTorch depende de la GPU y del controlador disponibles. [Paquetes oficiales para CUDA 13.2](https://download.pytorch.org/whl/cu132/torch/) · [Distribuciones de PyTorch por plataforma](https://pytorch.org/get-started/locally/) · [Dependencias de inferencia](requirements.txt)

```sh
python -m pip install "torch==2.15.0+cu132" --index-url https://download.pytorch.org/whl/cu132
python -m pip install -r requirements.txt
```

Los pesos y el tokenizador de cada modelo proceden de Hugging Face y pueden cargarse desde la caché local. La descarga inicial de Aya Expanse requiere una cuenta con las condiciones del modelo aceptadas y una sesión autenticada (`hf auth login`). La opción `--check-gpu` verifica el soporte de CUDA, BF16 nativo y SDPA. Las tres invocaciones posteriores reproducen la secuencia de modelos utilizada en el estudio. [Acceso a Aya Expanse](https://huggingface.co/CohereLabs/aya-expanse-8b)

```sh
python inferir.py --check-gpu
python inferir.py --model qwen-coder --dataset all --output pruebas_inferencia/predicciones
python inferir.py --model qwen-instruct --dataset all --output pruebas_inferencia/predicciones
python inferir.py --model aya-expanse --dataset all --output pruebas_inferencia/predicciones
```

Una ejecución interrumpida se reanuda con el mismo comando, entorno y directorio de salida. También es posible reproducir el procedimiento a pequeña escala. La variante siguiente toma una muestra de tres preguntas de Spider con semilla 42 y la guarda en una carpeta independiente.

```sh
python inferir.py --model qwen-coder --dataset spider --limit 3 --output pruebas_inferencia/muestra
```

El cuaderno de ejecución conserva un ejemplo del mensaje que recibió el modelo y contiene la secuencia de generación. El entorno del cuaderno se completa con `python -m pip install jupyterlab matplotlib`. La sesión se inicia con `jupyter lab`. [Cuaderno de ejecución](notebooks/ejecucion/inferencia.ipynb)

### Evaluación en SQLite

Para recalcular la exactitud por ejecución se necesitan las 20 bases SQLite de Spider 1.0 y las 11 del conjunto de desarrollo de BIRD (paquete del 27/06/2024). Dentro de una misma carpeta, el evaluador busca los archivos extraídos en `SPIDER/<db_id>.sqlite` y `BIRD/<db_id>.sqlite`. El argumento `/ruta/a/bases` representa esa carpeta. [Spider 1.0](https://yale-lily.github.io/spider) · [BIRD Dev Set](https://bird-bench.github.io/)

```sh
python evaluacion_text_to_sql/evaluar.py --predictions pruebas_inferencia/predicciones --databases /ruta/a/bases --output pruebas_inferencia/evaluacion
```

Para evaluar las predicciones originales, el directorio de entrada es `--predictions resultados_inferencia`. El evaluador escribe el resumen por modelo y partición (`metricas.csv`) y el detalle por pregunta (`detalle.csv`) en el directorio indicado en `--output`.

### Evaluación de Catastro en PostgreSQL

La evaluación de las predicciones archivadas utiliza la base `tunja`, el esquema `unidad_intervencion_18` y una conexión cifrada al puerto 5432. El controlador de PostgreSQL solo es necesario para esta etapa.

```sh
python -m pip install "psycopg[binary]==3.3.9"
```

El evaluador lee la configuración de conexión mediante libpq. En el siguiente ejemplo de PowerShell, los valores entre ángulos representan el servidor, la cuenta autorizada y la ubicación de su archivo local de contraseñas. La entrada de ese archivo tiene el formato `servidor:puerto:base:usuario:contraseña`. El archivo se conserva fuera del repositorio.

```powershell
$env:PGHOST = '<servidor autorizado>'
$env:PGPORT = '5432'
$env:PGDATABASE = 'tunja'
$env:PGUSER = '<usuario autorizado>'
$env:PGSSLMODE = 'require'
$env:PGPASSFILE = '<ruta al archivo local de contraseñas>'
```

```sh
python evaluacion_text_to_sql/evaluar.py --dataset CATASTRO --catastro-postgres --output pruebas_inferencia/evaluacion_catastro
```

El parámetro `--dataset CATASTRO` selecciona las 80 preguntas de transferencia y sus predicciones archivadas. Para evaluar una nueva generación, el mismo comando admite `--predictions pruebas_inferencia/predicciones`. La salida incluye el resumen por modelo y el detalle de la evaluación por pregunta, con los estados de ejecución y el número de filas cuando la consulta termina dentro de los límites. [Evaluador de PostgreSQL](evaluacion_text_to_sql/catastro_postgres.py)
