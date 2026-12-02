# Text-to-SQL con Schema Linking

Proyecto de preparación de datos, Schema Linking y generación de SQL con Spider, BIRD-SQL y Catastro. Los paths de los ejemplos son relativos a esta carpeta (`proyecto_jarm/`); no dependen de una ruta de usuario o de un disco específico.

## Requisitos

- Python 3.12 para el entorno local de datos, validación y evaluación CPU.
- Una GPU NVIDIA compatible con CUDA para entrenamiento e inferencia QLoRA. El entorno Colab instala sus propios PyTorch/CUDA; no se fuerza una rueda CUDA desde `requirements.txt`.
- Datos originales de Spider, BIRD-SQL y Catastro en `raw/`. Las bases BIRD son necesarias para Execution Accuracy de BIRD; Catastro EX requiere PostgreSQL/PostGIS.

Las versiones están fijadas en:

- `requirements.txt`: notebooks, procesamiento de datos y análisis CPU.
- `requirements-baseline-data.txt`: dependencias comunes del procesamiento.
- `requirements-colab.txt`: stack de inferencia/entrenamiento QLoRA para Colab, además de las dependencias comunes. PyTorch lo proporciona el runtime de Colab para conservar la compatibilidad CUDA.
- `requirements-catastro.txt`: driver para evaluación PostgreSQL local.

## Instalación

Desde la carpeta `proyecto_jarm/`, crea un entorno local e instala las dependencias CPU:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

En Windows, activa el entorno con `.venv\Scripts\activate`. Para registrar el kernel en VS Code/Jupyter, selecciona el entorno `.venv`.

En Colab, abre el proyecto desde Drive y ejecuta `%pip install -r requirements-colab.txt` antes del entrenamiento o inferencia. Para ejecutar Schema Linking con QLoRA en la rama experimental, usa el mismo stack y las dependencias de PyTorch compatibles con la GPU asignada. Para Catastro local, instala además `requirements-catastro.txt` y configura `CATASTRO_DSN` solo si vas a ejecutar Catastro EX.

## Datos y rutas

La estructura esperada es:

```text
proyecto_jarm/
├── configs/                 # Configuración de perfiles y modelo
├── data/
│   ├── processed/           # Maestro, catálogo de esquemas y split BIRD
│   ├── schema_linking/      # Relevancia y roles
│   ├── text_to_sql/         # Corpus listo para entrenamiento SQL
│   └── generator/           # JSONL y auditoría del generador
├── notebooks/               # Flujo de trabajo reproducible
├── outputs/                 # Reportes, checkpoints y resultados
├── raw/
│   ├── spider_data/
│   ├── bird_data/
│   │   ├── train_databases/<db_id>/<db_id>.sqlite
│   │   └── dev_databases/<db_id>/<db_id>.sqlite
│   └── catastro_data/
├── src/                     # Código importable del proyecto
├── requirements*.txt
└── README.md
```

Coloca las bases SQLite de las 14 bases reservadas de BIRD en `raw/bird_data/train_databases/` con la estructura `<db_id>/<db_id>.sqlite`. Los nombres de archivo y carpetas deben coincidir con `db_id`. Consulta `BASELINE_COLAB.md` para copiar los archivos originales y restaurar Catastro.

En Colab, el notebook monta Drive en una carpeta relativa al directorio de trabajo y resuelve el proyecto desde `TEXT_TO_SQL_DRIVE_PROJECT`, cuyo valor predeterminado es `text_to_sql_workspace/text_to_sql/proyecto_jarm` relativo a `MyDrive`. Si guardas el proyecto bajo otra carpeta de Drive, define esa variable con la ruta relativa nueva. En VS Code, abre el notebook desde el proyecto o desde una subcarpeta; el setup busca `src/` en el directorio actual y sus padres.

## Orden de ejecución

Ejecuta las etapas según el objetivo. La preparación de datos precede a los notebooks de entrenamiento y evaluación.

1. `01_exploracion_datos.ipynb`: inspecciona los archivos originales.
2. `02_consolidacion_datasets.ipynb`: crea el maestro, el catálogo de esquemas y la partición interna de BIRD.
3. `03_anotacion_schema_linking.ipynb`: parsea SQL gold y produce anotaciones de relevancia/roles.
4. `04_validacion_etiquetas.ipynb`: valida los datos y exporta reportes de calidad, estadísticas y corpus Schema Linking.
5. `05_inferencia_evaluacion_colab.ipynb` (opcional): ejecuta el baseline; necesita modelo y GPU.
6. `06_vista_datos_evaluacion.ipynb` (opcional): inspecciona ejemplos y prompts sin cargar modelo.
7. `07_sql_generator_dataset.ipynb`: prepara train, validation, BIRD test interno y Catastro test_transfer.
8. `08_sql_generator_format_audit.ipynb`: revisa tokenización y límites de contexto.
9. `09_sql_generator_qlora_pilot.ipynb`: entrena QLoRA y guarda el adaptador seleccionado.
10. `10_sql_generator_pilot_evaluation.ipynb`: evaluación piloto en validation.
11. `09_1_sql_generator_lightweight_evaluation.ipynb` (opcional): métricas textuales ligeras sobre predicciones guardadas.
12. `11_sql_generator_final_evaluation.ipynb`: calcula el informe con checkpoints existentes. La preparación de GPU y la inferencia pendiente están desactivadas por defecto; BIRD EX se ejecuta en CPU y Catastro EX es opcional.

Schema Linking con modelos tiene notebooks experimentales independientes; ejecuta esos notebooks después del corpus del paso 04 y no uses test/Catastro para seleccionar hiperparámetros.

Para ejecutar los notebooks 01–04 en orden desde el entorno local:

```bash
python run_notebooks.py
```

También se puede ejecutar un subconjunto por clave, por ejemplo `python run_notebooks.py 01 02`.

## Hardware y tiempos observados

Los tiempos varían con la disponibilidad de GPU, el almacenamiento y los límites de memoria. Estos valores son observaciones de esta corrida, no garantías:

| Etapa | Hardware observado | Tiempo aproximado |
|---|---|---:|
| Entrenamiento QLoRA, 2 épocas | NVIDIA A100-SXM4-80GB; Python 3.13.16; PyTorch 2.14.1+cu130 | 19.838 s, aproximadamente 5 h 31 min |
| Generación BIRD base, 1.432 ejemplos | NVIDIA T4, 14,56 GiB VRAM | mediana 4,16 s/ejemplo; aproximadamente 1 h 39 min usando mediana × cantidad |
| Generación BIRD adaptador, 1.432 ejemplos | NVIDIA T4, 14,56 GiB VRAM | mediana 8,63 s/ejemplo; aproximadamente 3 h 26 min |
| Generación Catastro base, 80 ejemplos | NVIDIA T4, 14,56 GiB VRAM | mediana 42,54 s/ejemplo; aproximadamente 57 min |
| Execution Accuracy BIRD | CPU + SQLite | decenas de minutos; algunas consultas pueden alcanzar el timeout de 15 s |

El entrenamiento guardó su mejor estado en la época 1. La generación Catastro-adaptador no se completó en la T4 por OOM en el primer ejemplo. Por eso no hay comparación pareada para Catastro.

## Pesos entrenados

El proyecto usa Qwen2.5-Coder-7B-Instruct como modelo base y un adaptador QLoRA como pesos entrenados. El adaptador está en:

```text
outputs/sql_generator/sql_generator_qlora_full_v1/adapter/
```

Comparte esa carpeta de Drive con permiso de lectura para el equipo/evaluadores; incluye `adapter_model.safetensors`, `adapter_config.json` y los archivos del tokenizer. No es necesario copiar los pesos completos del modelo base: el manifiesto fija su identificador y revisión. Conserva también `manifest.json`, `training_result.json` y `epoch_metrics.json` en la carpeta de la corrida para documentar configuración, época seleccionada y métricas.

## Resultados y artefactos

Los outputs están descritos en [outputs/README.md](outputs/README.md). Como referencia:

- `outputs/quality_reports/` y `outputs/statistics/`: auditorías y análisis descriptivo.
- `outputs/baseline/`: inferencia/evaluación baseline por corrida.
- `outputs/sql_generator/sql_generator_qlora_full_v1/`: entrenamiento y comparación piloto.
- `outputs/sql_generator/sql_generator_qlora_full_v1/final_evaluation/`: checkpoints finales, cobertura, CSV de métricas y `final_report.md`.

No interpretes `Execution Accuracy = null` como 0 %: indica que no hubo consultas gold evaluables. Reporta los numeradores y denominadores junto con la métrica.
