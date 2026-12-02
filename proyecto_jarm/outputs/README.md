# Guía de salidas del proyecto en Google Drive

Este README describe qué se guarda bajo `proyecto_jarm/outputs/`, cómo se relaciona con los datos y qué archivo consultar para cada resultado. En Drive, la carpeta del proyecto se organiza como:

```text
MyDrive/text_to_sql_workspace/text_to_sql/proyecto_jarm/
```

Los notebooks resuelven rutas desde la raíz del proyecto; conserva el árbol relativo al copiarlo entre Drive y un entorno local. Los resultados sobreviven al reinicio de Colab mientras estén escritos en la carpeta montada de Drive.

## Mapa general

```text
proyecto_jarm/
├── raw/                         # Fuentes originales y bases de evaluación
├── data/
│   ├── processed/               # Maestro, esquemas y partición BIRD
│   ├── text_to_sql/             # Corpus de entrada para generar SQL
│   └── schema_linking/          # Corpus de relevancia y roles
└── outputs/
    ├── baseline/               # Corridas del baseline de inferencia/evaluación
    ├── baseline_local/          # Corridas baseline guardadas localmente
    ├── quality_reports/         # Controles de calidad y revisión de datos
    ├── statistics/              # Tablas y gráficos descriptivos
    ├── logs/                    # Logs de preparación de datos
    └── sql_generator/
        └── sql_generator_qlora_full_v1/
            ├── adapter/         # Adaptador QLoRA y tokenizer
            ├── comparison/      # Piloto y comparación en validation
            └── final_evaluation/ # Predicciones reservadas y reporte final
```

`raw/` y `data/` son entradas o corpus procesados; `outputs/` contiene resultados de ejecución. No se deben confundir las predicciones guardadas con los datos de referencia.

## Salidas por etapa

### Calidad y estadísticas

`outputs/quality_reports/` contiene las tablas de auditoría generadas por el Notebook 04, por ejemplo:

- `validation_summary.csv`: controles aprobados y alertas.
- `duplicates.csv`: preguntas/SQL duplicados.
- `unresolved_references.csv`: referencias de esquema no resueltas.
- `questions_manual_review.csv`: preguntas que requieren revisión.
- `partition_distribution.csv`: distribución de fuentes y particiones.

`outputs/statistics/` guarda CSV y PNG con conteos por fuente/partición, tamaños de esquemas, distribución de relevancia/roles y construcciones SQL. Los CSV son los valores que se pueden reutilizar; los PNG son visualizaciones.

`outputs/logs/` guarda mensajes de preparación, parseo, validación y estadísticas. Sirven para investigar cómo se produjeron los artefactos.

### Baseline de inferencia

Cada subcarpeta bajo `outputs/baseline/` o `outputs/baseline_local/` representa una corrida identificada por fuente, partición y huella, por ejemplo:

```text
bird_validation_<huella>/
├── manifest.json
├── predictions.jsonl
├── evaluation.jsonl
├── exclusions.jsonl
└── metrics.json
```

- `manifest.json` congela el modelo, parámetros, ejemplos seleccionados y protocolo.
- `predictions.jsonl` contiene las predicciones incrementales; permite reanudar la inferencia.
- `evaluation.jsonl` contiene el resultado por ejemplo.
- `exclusions.jsonl` registra casos excluidos o pendientes.
- `metrics.json` contiene agregados y denominadores.

Las carpetas `baseline/` y `baseline_local/` son destinos distintos. Conserva la huella del nombre y el manifiesto al copiar una corrida; no combines archivos de corridas diferentes.

### Entrenamiento QLoRA del generador

La corrida usada por los Notebooks 09–11 vive en:

```text
outputs/sql_generator/sql_generator_qlora_full_v1/
```

- `manifest.json`: configuración congelada de entrenamiento y datos.
- `epoch_metrics.json`: NLL de train y validation por época.
- `training_result.json`: mejor época, NLL seleccionada, tiempo y memoria pico.
- `adapter/`: pesos LoRA (`adapter_model.safetensors`), `adapter_config.json` y tokenizer. No es el modelo base completo.
- `validation_schema_link_oracle_smoke.json`: comprobación diagnóstica del formato/oráculo.

Conserva toda esta carpeta para poder cargar el adaptador o reproducir la evaluación.

### Comparación piloto

`comparison/` contiene resultados exploratorios sobre validation, no sobre los conjuntos finales reservados:

- `generation_progress/base_predictions.json` y `adapter_predictions.json`: checkpoints incrementales de generación.
- `validation_base_vs_adapter.csv`: métricas por ejemplo de base y adaptador.
- `summary.csv`: agregados del piloto.
- `execution_details.csv` y `execution_summary.csv`: EX por ejemplo y resumida, si se ejecutó.
- `manifest.json`: parámetros y alcance de esa comparación.
- `lightweight_evaluation/`: evaluación textual ligera; incluye cobertura, métricas pareadas por ejemplo y resumen.

Un piloto sirve para diagnóstico; no sustituye las métricas finales ni debe presentarse como resultado sobre test.

### Evaluación final disponible

El Notebook 11 guarda los artefactos en:

```text
outputs/sql_generator/sql_generator_qlora_full_v1/final_evaluation/
├── test_internal/
│   ├── base_predictions.json
│   └── adapter_predictions.json
├── catastro_transfer/
│   ├── base_predictions.json
│   └── adapter_predictions.json
├── prediction_coverage.csv
├── text_metrics_by_example.csv
├── text_metrics_summary.csv
├── execution_details.csv
├── execution_summary.csv
└── final_report.md
```

Los JSON de predicciones guardan el progreso por `example_id`; si se reinicia una sesión, el notebook puede continuar desde el último checkpoint. El código de instalación, preflight y generación se conserva en el Notebook 11, pero queda desactivado por defecto para elaborar el informe con las corridas completas disponibles.

En el estado documentado de esta evaluación:

- BIRD `test_internal`: 1.432/1.432 predicciones para base y adaptador.
- Catastro `test_transfer`: 80/80 para base; adaptador sin predicciones por falta de VRAM durante la primera entrada.
- La comparación pareada es válida para BIRD. Catastro base es descriptivo y no se compara contra un adaptador ausente.
- En el último EX guardado, BIRD base obtuvo 544/1.296 gold evaluables (41,98 %) y el adaptador 324/1.308 (24,77 %). La ejecución fue de 1.146/1.296 (88,43 %) para base y 935/1.308 (71,48 %) para adaptador.
- Los denominadores EX difieren porque algunas ejecuciones del SQL gold se interrumpieron por el timeout. Por eso hay que reportar `n_gold_evaluable` junto con la exactitud; los detalles por pregunta están en `execution_details.csv`.

`prediction_coverage.csv` muestra el número esperado, guardado y cobertura por combinación. Las combinaciones incompletas no entran en las métricas del informe.

## Cómo leer las métricas

- **Parse validity**: proporción de predicciones que se pueden parsear como una consulta SQL. No demuestra que la consulta responda correctamente.
- **Normalized exact match**: coincidencia textual después de normalizar espacios y mayúsculas. Es una señal estricta y puede marcar como distintas dos consultas semánticamente equivalentes.
- **Execution Accuracy (EX)**: predicciones con resultado equivalente dividido por los casos cuyo SQL gold pudo ejecutarse. La evaluación usa las bases y límites configurados.
- **Execution rate**: predicciones ejecutables dividido por los casos gold evaluables.
- `n_gold_evaluable = 0` produce EX `null`/`None`, no cero. Significa que no hubo denominador —por ejemplo, faltaban bases SQLite o el gold agotó el tiempo—.
- `execution_details.csv` permite ver el motivo por pregunta; `execution_summary.csv` contiene los agregados.

La EX de BIRD necesita las 14 bases reservadas del split interno en:

```text
raw/bird_data/train_databases/<db_id>/<db_id>.sqlite
```

La EX de Catastro es opcional y requiere PostgreSQL/PostGIS restaurado y `CATASTRO_DSN` configurado. La celda de EX del Notebook 11 evalúa BIRD por defecto; Catastro se activa con `RUN_CATASTRO_EX = True`.

## Qué notebook produce cada salida

| Notebook | Función | Salida principal |
|---|---|---|
| 01–02 | Exploración y consolidación | `data/processed/` |
| 04 | Validación y estadísticas | `outputs/quality_reports/`, `outputs/statistics/` |
| 05 | Inferencia baseline | `outputs/baseline/` |
| 07 | Dataset de generación SQL | `data/text_to_sql/` o `data/generator/`, según la versión del notebook |
| 09 | Entrenamiento QLoRA | `outputs/sql_generator/<run>/` |
| 10 | Evaluación piloto | `outputs/sql_generator/<run>/comparison/` |
| 09.1 | Evaluación textual ligera | `comparison/lightweight_evaluation/` |
| 11 | Métricas finales y reporte disponible | `final_evaluation/` |

## Reglas prácticas

1. No borres `manifest.json`: documenta qué configuración produjo cada salida.
2. No reemplaces un checkpoint parcial por uno de otra corrida; el notebook verifica IDs y huellas.
3. Copia carpetas completas al mover resultados desde Drive, especialmente `manifest.json` junto a predicciones/métricas.

