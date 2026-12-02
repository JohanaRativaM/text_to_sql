"""Evalúa las predicciones guardadas y exporta las métricas por pregunta y corrida."""
from __future__ import annotations

import argparse
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, nullcontext
from functools import partial
from pathlib import Path
from statistics import median

import pandas as pd
import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.baseline_inference import prediction_records, read_json, write_text

MODELS = ("qwen-coder", "qwen-instruct", "aya-expanse")
PARTITIONS = (("SPIDER", "validation"), ("BIRD", "validation"), ("CATASTRO", "test_transfer"))
MAX_ROWS = 100_000
TIMEOUT_SECONDS = 10
SQLITE_ACTIONS = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION,
                  sqlite3.SQLITE_RECURSIVE}


def parse_query(sql, dialect):
    if not sql:
        return None
    try:
        # Una consulta SELECT, un CTE o una operación de conjunto, sin sentencias adicionales.
        parsed = [node for node in sqlglot.parse(sql, read=dialect) if node is not None]
    except (SqlglotError, RecursionError):
        return None
    return parsed[0] if len(parsed) == 1 and isinstance(parsed[0], exp.Query) else None


def canonical_query(query, dialect):
    if query is None:
        return None
    try:
        return query.sql(dialect=dialect, normalize=True, comments=False,
                         unsupported_level=sqlglot.ErrorLevel.RAISE)
    except (SqlglotError, RecursionError):
        return None


def authorize_read(action, name, function, *_):
    if action not in SQLITE_ACTIONS or (action == sqlite3.SQLITE_FUNCTION and function == "load_extension"):
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def execute(conn, sql):
    deadline = time.monotonic() + TIMEOUT_SECONDS
    conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 1000)
    try:
        with closing(conn.execute(sql)) as cursor:
            if cursor.description is None:
                return "sql_error", None
            columns = len(cursor.description)
            rows = cursor.fetchmany(MAX_ROWS + 1)
    except sqlite3.Error as exc:
        code = getattr(exc, "sqlite_errorcode", None)
        return ("timeout" if code == sqlite3.SQLITE_INTERRUPT else "sql_error"), None
    if len(rows) > MAX_ROWS:
        return "row_limit", None
    return "ok", (columns, rows)


def compare_rows(predicted, gold, source, ordered):
    pred_columns, pred_rows = predicted
    gold_columns, gold_rows = gold
    if pred_columns != gold_columns:
        return False
    if source == "BIRD":
        return set(pred_rows) == set(gold_rows)
    if ordered:
        return pred_rows == gold_rows
    return Counter(pred_rows) == Counter(gold_rows)


def score_queries(gold, records, source, ordered, execute_query):
    gold_status, reference = execute_query(gold)
    results, counts = {}, {}
    if gold_status == "ok":
        for sql in dict.fromkeys(record["sql_generated"] for record in records if record["sql_generated"]):
            status, predicted = execute_query(sql)
            results[sql] = (status, status == "ok" and compare_rows(predicted, reference, source, ordered))
            counts[sql] = len(predicted[1]) if predicted is not None else None
    return gold_status, results, len(reference[1]) if reference is not None else None, counts


def evaluate_example(task, postgres=None):
    meta, records, cache = task
    source, dialect, db_id = (meta[key] for key in ("source", "dialect", "db_id"))
    gold = meta["sql_gold"]
    gold_query = parse_query(gold, dialect)
    gold_canonical = canonical_query(gold_query, dialect)
    ordered = gold_query is not None and gold_query.args.get("order") is not None
    path = cache / source / f"{db_id}.sqlite"
    if source == "CATASTRO" and postgres is not None:
        gold_status, sql_results, reference_count, counts = postgres.run_question(
            partial(score_queries, gold, records, source, ordered))
    elif dialect == "sqlite" and path.is_file():
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as conn:
            # wta_1 contiene valores TEXT con bytes que no forman UTF-8 válido.
            conn.text_factory = lambda value: value.decode("utf-8", errors="surrogateescape")
            conn.execute("PRAGMA query_only=ON")
            conn.set_authorizer(authorize_read)
            gold_status, sql_results, _, _ = score_queries(gold, records, source, ordered, partial(execute, conn))
    else:
        gold_status, sql_results = "database_unavailable", {}

    for record in records:
        sql = record["sql_generated"]
        query = parse_query(sql, dialect)
        canonical = canonical_query(query, dialect)
        if source == "CATASTRO" and postgres is not None:
            record.update(reference_rows=reference_count, prediction_rows=counts.get(sql))
        record.update(
            sql_present=bool(sql),
            parse_ok=query is not None,
            exact_text=bool(sql) and sql.strip().removesuffix(";").rstrip() == gold.strip().removesuffix(";").rstrip(),
            exact_normalized=canonical is not None and canonical == gold_canonical,
            reference_execution=gold_status,
            prediction_execution=sql_results.get(sql, ("not_executed", None))[0],
            execution_correct=sql_results.get(sql, ("not_executed", False))[1] if gold_status == "ok" else None,
        )
    return records


def summarize(manifest, records):
    flags = ("sql_present", "parse_ok", "exact_text", "exact_normalized", "execution_correct")
    eligible = sum(record["execution_correct"] is not None for record in records)
    return {
        "model": manifest["model_alias"], "source": manifest["source"], "split": manifest["split"],
        "expected": len(manifest["selected"]), "recorded": len(records),
        **{key: sum(record[key] is True for record in records) for key in flags},
        "excluded_context": sum(record["status"] == "excluded_context_length" for record in records),
        "execution_eligible": eligible,
        "execution_ok": sum(record["prediction_execution"] == "ok" for record in records),
        "input_tokens_median": median([r["input_tokens"] for r in records]) if records else None,
        "run_id": manifest["run_id"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=ROOT / "resultados_inferencia",
                        help="Directorio de corridas organizado por modelo y partición.")
    parser.add_argument("--master", type=Path, default=ROOT / "master_dataset.parquet",
                        help="Maestro con las consultas de referencia.")
    parser.add_argument("--databases", type=Path, default=Path.home() / ".cache" / "text-to-sql-evaluacion",
                        help="Carpeta con archivos SPIDER/<db_id>.sqlite y BIRD/<db_id>.sqlite.")
    parser.add_argument("--output", type=Path, default=ROOT / "pruebas_inferencia" / "evaluacion",
                        help="Directorio de salida para metricas.csv y detalle.csv.")
    parser.add_argument("--dataset", type=str.upper, choices=["ALL", *(s for s, _ in PARTITIONS)], default="ALL")
    parser.add_argument("--catastro-postgres", action="store_true",
                        help="Evalúa Catastro en la conexión PostgreSQL configurada mediante las variables de libpq.")
    parser.add_argument("--schemas", type=Path, default=ROOT / "schemas.json",
                        help="Catálogo con las relaciones del esquema de Catastro.")
    args = parser.parse_args()
    if args.catastro_postgres and args.dataset not in ("ALL", "CATASTRO"):
        parser.error("--catastro-postgres requiere el conjunto CATASTRO o ALL.")

    master = pd.read_parquet(args.master).set_index("example_id")
    if not master.index.is_unique:
        raise ValueError("El maestro requiere un example_id único por pregunta.")
    questions = master[["source", "split", "db_id", "schema_id", "dialect", "sql_gold"]].to_dict("index")
    manifests, by_example = [], defaultdict(list)
    for source, split in PARTITIONS:
        if args.dataset not in ("ALL", source):
            continue
        for model in MODELS:
            pattern = f"{source.lower()}_{split}_*/manifest.json"
            for path in sorted((args.predictions / model).glob(pattern)):
                manifest = read_json(path)
                if (manifest["model_alias"], manifest["source"], manifest["split"]) != (model, source, split):
                    raise ValueError(f"El manifiesto no corresponde con la carpeta de la corrida: {path}")
                run_dir = f"{source.lower()}_{split}_{manifest['run_id'][:16]}"
                if path.parent.name != run_dir or manifest.get("schema_mode", "complete") not in ("complete", "full"):
                    raise ValueError(f"Se esperaba una corrida con esquema completo en {path}")
                manifests.append(manifest)
                for example_id, record in prediction_records(path.parent, manifest).items():
                    reference = questions[example_id]
                    if any(record[key] != reference[key] for key in ("source", "split", "db_id", "schema_id", "dialect")):
                        raise ValueError(f"Predicción incompatible con el maestro: {example_id}")
                    by_example[example_id].append({**record, "model": model})
    if not manifests:
        parser.error(f"No se encontraron manifiestos de inferencia en {args.predictions}.")

    databases = args.databases.resolve()
    selected_questions = (questions[example_id] for example_id in by_example)
    sqlite_files = {databases / question["source"] / f"{question['db_id']}.sqlite"
                    for question in selected_questions if question["dialect"] == "sqlite"}
    if sqlite_files:
        available = sum(path.is_file() for path in sqlite_files)
        print(f"Bases SQLite disponibles para evaluar por ejecución: {available}/{len(sqlite_files)} en {databases}.",
              flush=True)
    tasks = ((questions[example_id], records, databases) for example_id, records in by_example.items())
    detail = []
    backend = nullcontext()
    if args.catastro_postgres:
        from catastro_postgres import PostgresCatastro

        ids = {questions[k]["schema_id"] for k in by_example if questions[k]["source"] == "CATASTRO"}
        if len(ids) != 1:
            parser.error("La evaluación PostgreSQL requiere predicciones de un único esquema Catastro.")
        backend = PostgresCatastro(read_json(args.schemas)[ids.pop()], TIMEOUT_SECONDS, MAX_ROWS)
    with backend as postgres, ThreadPoolExecutor(max_workers=1 if postgres else 4) as pool:
        for index, records in enumerate(pool.map(partial(evaluate_example, postgres=postgres), tasks), 1):
            detail.extend(records)
            if index % (10 if postgres else 500) == 0:
                print(f"{index}/{len(by_example)} preguntas evaluadas", flush=True)

    by_run = defaultdict(list)
    for row in detail:
        by_run[row["run_id"]].append(row)
    summaries = [summarize(manifest, by_run[manifest["run_id"]]) for manifest in manifests]

    fields = ("source", "split", "db_id", "example_id", "model", "run_id", "status",
              "input_tokens", "output_tokens", "generation_seconds", "sql_present", "parse_ok", "exact_text",
              "exact_normalized", "reference_execution", "prediction_execution", "execution_correct")
    if args.catastro_postgres:
        fields += ("reference_rows", "prediction_rows")
    scores = pd.DataFrame(detail, columns=fields).sort_values(["source", "model", "example_id", "run_id"])
    if args.catastro_postgres:
        scores = scores.astype({"reference_rows": "Int64", "prediction_rows": "Int64"})
    write_text(args.output / "metricas.csv", pd.DataFrame(summaries).to_csv(index=False, lineterminator="\n"))
    write_text(args.output / "detalle.csv", scores.to_csv(index=False, lineterminator="\n"))
    print(f"{len(detail)} registros en {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
