# Inferencia y evaluación Text-to-SQL en Google Colab

El notebook `notebooks/05_inferencia_evaluacion_colab.ipynb` ejecuta Qwen2.5-Coder-7B-Instruct con una pregunta y el esquema completo de su base. Genera una predicción por `example_id`. La evaluación usa `sql_gold` después de generar. El helper previo `build_generator_example()` usa tablas relevantes y roles derivados del SQL gold, por lo que el baseline construye su entrada directamente desde el catálogo de esquemas.

## Datos verificados

Se reconstruyeron `data/processed/master_dataset.parquet`, `data/processed/schemas.json` y `data/processed/bird_db_split.json` desde `data/data/raw/`. Los tres quedan en la copia local del proyecto y Git ignora `data/`. El notebook reutiliza el maestro y el catálogo cuando existen. Si falta alguno, llama a los constructores existentes. `sql_analysis.parquet`, los Parquet de anotaciones y los JSONL de relevancia y roles quedan fuera de este baseline.

| Fuente | Preguntas originales | Esquema | Base ejecutable |
|---|---|---|---|
| Spider | `train_spider.json` y `dev.json` con `db_id`, `question`, `query` y campos de tokenización y análisis SQL | `tables.json` con nombres originales y normalizados, tipos, PK y FK | SQLite en `data/data/raw/spider_data/database/<db_id>/<db_id>.sqlite`. Hay 166 archivos y están las 160 bases usadas por train y validation |
| BIRD | `train.json` y `dev.json` con `db_id`, `question`, `SQL`, `evidence`. Dev incluye `question_id` y `difficulty` | `train_tables.json` y `dev_tables.json` con la misma estructura de metadatos | Los SQLite de BIRD faltan en la copia local |
| Catastro | `catastral_SQL.xlsx`, columnas de número, `Regla` y `SQL (unidad_intervencion_18)` | `bd_catastro_test.sql` con el esquema `unidad_intervencion_18`, 232 tablas, 1 vista, tipos de PostgreSQL, PK y FK | Archivo `data/data/raw/catastro_data/bd_catastro_test` en formato custom `PGDMP`. También hay un respaldo en SQL plano con datos `COPY`. Faltan restaurar el servidor PostgreSQL de evaluación y habilitar PostGIS |

El maestro tiene `example_id`, `source`, `db_id`, `split`, `source_split`, `source_file`, `source_index`, `question`, `sql_gold`, `evidence`, `dialect`, `schema_id`, `schema_reference`, `difficulty`, `is_duplicate_question_sql`, `duplicate_group_id` y `source_row_number` para Catastro. `example_id` usa `<SOURCE>-<source_split>-<índice>`. `schema_id` usa `<SOURCE>:<db_id>` para enlazar con las 247 entradas de `schemas.json`. Spider y BIRD usan los tipos publicados por cada benchmark. Catastro conserva las columnas y tipos extraídos del dump en una representación compacta, con las claves y la definición de la vista.

| Dataset | Partición | Preguntas | Bases |
|---|---|---:|---:|
| Spider | train | 7.000 | 140 |
| Spider | validation | 1.034 | 20 |
| BIRD | train | 7.996 | 55 |
| BIRD | validation | 1.534 | 11 |
| BIRD | test | 1.432 | 14 |
| Catastro | test_transfer | 80 | 1 |

`validation` corresponde al `dev` original de Spider y BIRD. El `test` de BIRD es la reserva interna de 14 bases del train original y usa sus mismos SQLite. Spider `test` queda fuera del maestro del proyecto. El perfil predeterminado selecciona solo Spider `validation`, BIRD `validation` y Catastro `test_transfer`. En total son 2.648 preguntas. El maestro conserva las filas de entrenamiento y el notebook filtra por `source` y `split` antes de generar.

## Qué copiar a Drive

Crea `MyDrive/text_to_sql/proyecto_jarm/`. Las rutas locales y de destino de la tabla son relativas a `proyecto_jarm/`. Puedes cambiar la raíz y las rutas de datos en la primera celda.

| Ruta local original | Ruta esperada en Drive | Uso |
|---|---|---|
| `notebooks/05_inferencia_evaluacion_colab.ipynb` | `notebooks/05_inferencia_evaluacion_colab.ipynb` | Generación y evaluación en Colab. Abre este archivo en Colab |
| `notebooks/06_vista_datos_evaluacion.ipynb` | `notebooks/06_vista_datos_evaluacion.ipynb` | Vista opcional en CPU de las preguntas seleccionadas y del prompt completo de cada fuente |
| `src/{__init__,config,data_loader,schema_parser,baseline_data,baseline_inference,baseline_evaluation}.py` | Los mismos siete archivos en `src/` | Código para generación y evaluación |
| `configs/baseline_colab.json` | `configs/baseline_colab.json` | Modelo, perfiles y protocolo de evaluación |
| `requirements-colab.txt` y `requirements-baseline-data.txt` | Los mismos dos archivos en la raíz | Dependencias de Colab y del procesamiento |
| `data/processed/{master_dataset.parquet,schemas.json,bird_db_split.json}` | Los mismos tres archivos en `data/processed/` | Preguntas, SQL de referencia y catálogo para generación y evaluación. Conserva el JSON de la partición si necesitas reconstruir el maestro |
| `data/data/raw/spider_data/database/<db_id>/<db_id>.sqlite` | `raw/spider_data/database/<db_id>/<db_id>.sqlite` | Solo evaluación SQLite de Spider |
| Descarga pendiente de `train.zip` de BIRD | `raw/bird_data/train_databases/<db_id>/<db_id>.sqlite` | Solo si se configura la prueba interna de BIRD (`test`) |
| Descarga pendiente de `dev.zip` de BIRD | `raw/bird_data/dev_databases/<db_id>/<db_id>.sqlite` | Solo evaluación de BIRD validation |
| `data/data/raw/catastro_data/bd_catastro_test` | Se queda local, en su ruta original | Solo evaluación de Catastro, restauración con `pg_restore` |
| `requirements-catastro.txt` | Se queda local, en la raíz | Dependencias del evaluador de Catastro |

Descarga **Dev Set** de BIRD-SQL para el perfil predeterminado. **Train Set** solo hace falta para la prueba interna de BIRD. Extrae los archivos, abre el archivo interno de bases si la descarga los empaqueta por separado y copia las carpetas que contienen los SQLite. Debe quedar exactamente un nivel `<db_id>/` inmediatamente debajo de `train_databases/` o `dev_databases/`. Contrasta los `db_id` con los `train_tables.json` y `dev_tables.json` locales. Si falta un SQLite, la generación puede completarse y la evaluación queda pendiente para esa pregunta. [Descargas oficiales de BIRD-SQL](https://bird-bench.github.io/)

### Copia alternativa para reconstruir los procesados

Si ya copiaste el maestro y el catálogo recién generados, puedes omitir esta copia. De otro modo, copia estos nueve archivos. Desde la raíz de `proyecto_jarm/` también puedes reconstruir los procesados localmente con `python -m pip install -r requirements-baseline-data.txt` y `python -m src.baseline_data --raw data/data/raw`.

| Ruta local | Ruta en Drive |
|---|---|
| `data/data/raw/spider_data/train_spider.json` | `raw/spider_data/train_spider.json` |
| `data/data/raw/spider_data/dev.json` | `raw/spider_data/dev.json` |
| `data/data/raw/spider_data/tables.json` | `raw/spider_data/tables.json` |
| `data/data/raw/bird_data/train.json` | `raw/bird_data/train.json` |
| `data/data/raw/bird_data/dev.json` | `raw/bird_data/dev.json` |
| `data/data/raw/bird_data/train_tables.json` | `raw/bird_data/train_tables.json` |
| `data/data/raw/bird_data/dev_tables.json` | `raw/bird_data/dev_tables.json` |
| `data/data/raw/catastro_data/catastral_SQL.xlsx` | `raw/catastro_data/catastral_SQL.xlsx` |
| `data/data/raw/catastro_data/bd_catastro_test.sql` | `raw/catastro_data/bd_catastro_test.sql` |

## Primera ejecución en Colab

1. Abre el notebook, habilita una GPU en **Entorno de ejecución** y ejecuta la celda de rutas. Autoriza el montaje de Drive.
2. Instala las dependencias desde el propio notebook. La celda de preparación muestra cuántas preguntas se seleccionarán y verifica que cada una tenga su esquema. El perfil predeterminado `evaluation` cubre las tres particiones completas. Para comprobar la instalación con una corrida pequeña, usa `smoke`, que selecciona cinco preguntas de Spider validation y cinco de BIRD validation.
3. Fija el prompt, el modelo, el presupuesto y los límites antes de usar `evaluation` o `transfer`. La primera corrida de Catastro guarda `catastro_transfer_lock.json` en la raíz de salida y rechaza cambios en la huella de esa corrida. Conserva ese archivo junto con los resultados. Usa Catastro solo para medir transferencia.
4. Ejecuta las celdas de generación y evaluación. Los archivos quedan en `outputs/baseline/`. `pending_database` indica que aún falta una base ejecutable.
5. Usa `validation` para ejecutar solo Spider y BIRD o `transfer` para ejecutar solo Catastro. En `configs/baseline_colab.json` cada trabajo define `source`, `split`, `limit` y opcionalmente `context_budget`. `limit: null` selecciona la partición completa. Fija explícitamente `use_evidence` para BIRD. El valor inicial es `false`.

El checkpoint usa la revisión `c03e6d358207e414f1eca0bb1891e29f1db0e242`. Las versiones de las bibliotecas se fijan en los archivos de dependencias. El notebook conserva PyTorch CUDA de Colab, exige PyTorch 2.4 o posterior y registra versiones, GPU, VRAM y tipo de cálculo. Usa NF4 de 4 bits con doble cuantización, BF16 si la GPU lo admite y FP16 en los demás casos. La inferencia usa batch de uno, `do_sample=False`, `eval()`, `torch.inference_mode()`, plantilla oficial y solo decodifica tokens nuevos. [Modelo de Qwen](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct) · [Compatibilidad de bitsandbytes](https://huggingface.co/docs/bitsandbytes/en/installation)

El checkpoint tiene un límite nativo de 32.768 tokens. El presupuesto práctico inicial es 8.192 para Spider y BIRD, y 28.672 para Catastro. Incluye 512 tokens reservados para la salida. El tokenizer oficial midió entre 26.078 y 26.141 tokens de entrada para Catastro, con las 80 preguntas admitidas a ese presupuesto. La memoria necesaria para generar en ese contexto depende del entorno GPU. Si hay errores de memoria, quedan visibles como `generation_oom`. Si el presupuesto es menor que la entrada completa más la reserva, se registra `excluded_context_length`. [Configuración nativa del checkpoint](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct/blob/c03e6d358207e414f1eca0bb1891e29f1db0e242/config.json)

### Resultados y reanudación

Cada directorio `<fuente>_<partición>_<huella>/` contiene `manifest.json` con los IDs y parámetros congelados y `predictions.jsonl` con una fila por pregunta. Se guardan la pregunta, el SQL gold, la salida cruda decodificada, el SQL extraído, los tokens, el tiempo y el estado. La limpieza solo retira un bloque Markdown que envuelve la respuesta completa. Ejecuta una sola sesión por carpeta de salida. Con el mismo entorno y configuración se recupera el registro incremental. Puedes evaluar de nuevo una corrida exportada indicando su ruta en `EXPORTED_RUNS`.

La evaluación escribe `evaluation.jsonl`, `exclusions.jsonl` y `metrics.json` en cada directorio. `context_coverage` es admitidos entre seleccionados. Si todavía faltan predicciones, se informa el número pendiente y la cobertura se marca incompleta. `execution_accuracy` es equivalentes entre efectivamente evaluables. Un ejemplo admitido entra al denominador cuando la base existe y el gold produce un resultado dentro de los límites. Cuenta como incorrecto si la predicción falla, da un resultado diferente o no devuelve SQL. Las exclusiones de contexto y las referencias pendientes quedan visibles con su propio conteo. EX se guarda como `null` cuando el denominador es cero. `partial_selection`, `partial_evaluation` y `partial_run` muestran el alcance real.

Se usa un comparador común para las tres fuentes. Compara columnas por posición y cantidad, sin depender de los nombres de salida. Si el gold tiene un `ORDER BY` externo, compara secuencias de filas. En otros casos usa un multiconjunto que conserva duplicados. `NULL` solo equivale a otro `NULL`. Enteros, flotantes y decimales se comparan numéricamente mediante su representación decimal, con igualdad exacta y sin tolerancia. Texto, booleanos y bytes mantienen sus propios tipos. PostGIS se compara por los valores devueltos por el driver, incluida la representación de las geometrías. Los límites iniciales son 15 segundos por consulta y 100.000 filas de resultado. Superar un límite de la consulta de referencia deja la evaluación pendiente. Este protocolo corresponde a las bases suministradas, con los denominadores anteriores. El Test Suite oficial de Spider requiere bases derivadas adicionales y el script original de BIRD compara conjuntos, lo que descarta duplicados. [Evaluador oficial de Spider](https://github.com/taoyds/test-suite-sql-eval) · [Evaluador original de BIRD](https://github.com/AlibabaResearch/DAMO-ConvAI/blob/main/bird/llm/src/evaluation.py)

## Evaluación local de Catastro

Desde `proyecto_jarm/`, usa un servidor PostgreSQL dedicado en localhost con PostGIS instalado. El archivo custom local se generó con `pg_dump` 17.5 desde PostgreSQL 12.22. Usa un cliente `pg_restore` 17.5 o posterior compatible y un servidor compatible con su versión de PostGIS. Antes de restaurar, comprueba con `pg_restore --list data/data/raw/catastro_data/bd_catastro_test` que el respaldo contiene el esquema y sus entradas `TABLE DATA`. Los siguientes comandos suponen que el administrador local se llama `postgres` y que `catastro_eval_db` es una base nueva. [Restauración con pg_restore](https://www.postgresql.org/docs/current/app-pgrestore.html) · [Instalación de PostGIS](https://postgis.net/documentation/getting_started/)

~~~powershell
createdb -h 127.0.0.1 -U postgres catastro_eval_db
psql -h 127.0.0.1 -U postgres -d catastro_eval_db -v ON_ERROR_STOP=1 -c "CREATE EXTENSION IF NOT EXISTS postgis WITH SCHEMA public"
pg_restore -h 127.0.0.1 -U postgres -d catastro_eval_db --exit-on-error --single-transaction --no-owner --no-privileges ./data/data/raw/catastro_data/bd_catastro_test
psql -h 127.0.0.1 -U postgres -d catastro_eval_db -v ON_ERROR_STOP=1
~~~

En la consola de `psql`, confirma PostGIS y que se cargaron los datos. Crea un usuario dedicado con acceso de lectura para el evaluador. Usa el prompt de `\password` y configura las credenciales locales de libpq en `pgpass.conf` en Windows o `~/.pgpass` en Linux.

~~~sql
SELECT public.postgis_full_version();
SELECT COUNT(*) FROM unidad_intervencion_18.lc_predio;
CREATE ROLE catastro_eval LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION NOBYPASSRLS;
REVOKE CREATE ON SCHEMA public FROM PUBLIC;
GRANT CONNECT ON DATABASE catastro_eval_db TO catastro_eval;
GRANT USAGE ON SCHEMA unidad_intervencion_18, public TO catastro_eval;
GRANT SELECT ON ALL TABLES IN SCHEMA unidad_intervencion_18 TO catastro_eval;
ALTER ROLE catastro_eval IN DATABASE catastro_eval_db SET default_transaction_read_only = on;
\password catastro_eval
\q
~~~

Copia desde Drive el directorio `catastro_test_transfer_<huella>` completo a `./outputs/baseline/`. Sustituye `REEMPLAZA_CON_HUELLA` por el sufijo real de la carpeta. Conserva la misma versión de `src/baseline_evaluation.py` usada en Colab. Ejecuta desde `proyecto_jarm/`.

~~~powershell
python -m pip install -r requirements-catastro.txt
$env:CATASTRO_DSN = 'host=127.0.0.1 port=5432 dbname=catastro_eval_db user=catastro_eval'
python -m src.baseline_evaluation --run-dir ./outputs/baseline/catastro_test_transfer_REEMPLAZA_CON_HUELLA
~~~

El evaluador verifica el rol, PostGIS en `public` y la presencia del esquema restaurado. Usa transacciones de solo lectura y límites de PostgreSQL. Escribe las métricas en la carpeta de la corrida. Mantén el servidor aislado y usa los datos del respaldo durante toda la evaluación.

## Verificaciones locales

Se validaron el formato del notebook y la sintaxis de sus celdas, la reconstrucción del maestro y el catálogo, la resolución de dependencias con pip para Windows y para ruedas Linux x86-64 de Python 3.12, el conteo de tokens con el tokenizer oficial, y las 1.034 consultas gold de Spider validation en SQLite. Se comprobó con respuestas simuladas la reanudación, el contexto, el timeout, la comparación y los denominadores. Quedan pendientes la generación con pesos de Qwen sobre GPU de Colab, la evaluación de BIRD con sus bases y la ejecución de referencias y predicciones en PostgreSQL/PostGIS.

