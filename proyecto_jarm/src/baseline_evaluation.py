"""Execution accuracy on read-only SQLite or an isolated Catastro PostgreSQL."""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import time
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

import sqlglot
from sqlglot import exp

from src.baseline_inference import (canonical_json, digest, parse_eval_settings, prediction_records,
                                    read_json, source_hash, write_json, write_text)
from src.config import CATASTRO_PG_SCHEMA

COMPARISON = "positional_columns_ordered_if_gold_orders_else_multiset_v1"


class QueryFailure(Exception):
    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind


@dataclass
class QueryResult:
    columns: int
    rows: list[tuple]


def read_query(sql: str | None, dialect: str) -> exp.Query:
    if not sql or not sql.strip():
        raise QueryFailure("empty_sql", "Consulta vacía.")
    try:
        nodes = [node for node in sqlglot.parse(sql, read=dialect)
                 if node is not None and not isinstance(node, exp.Semicolon)]
    except (sqlglot.errors.SqlglotError, RecursionError) as exc:
        raise QueryFailure("invalid_sql", str(exc)) from exc
    if (len(nodes) != 1 or not isinstance(nodes[0], exp.Query)
        or nodes[0].find(exp.DDL, exp.DML, exp.Into, exp.Lock) is not None):
        raise QueryFailure("unsafe_sql", "Se requiere una sola consulta SELECT de lectura.")
    return nodes[0]


def normalize(value):
    if value is None:
        return ("null",)
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, (int, float, Decimal)):
        number = Decimal(str(value))
        return ("number", number if number.is_finite() else str(number))
    if isinstance(value, (list, tuple)):
        return ("array", tuple(normalize(item) for item in value))
    if isinstance(value, dict):
        return ("object", tuple(sorted((key, normalize(item)) for key, item in value.items())))
    if isinstance(value, (bytes, bytearray, memoryview)):
        return ("bytes", bytes(value))
    return (type(value).__name__, value)


def equivalent(gold: QueryResult, prediction: QueryResult, ordered: bool) -> bool:
    if gold.columns != prediction.columns or len(gold.rows) != len(prediction.rows):
        return False
    left = [tuple(map(normalize, row)) for row in gold.rows]
    right = [tuple(map(normalize, row)) for row in prediction.rows]
    return left == right if ordered else Counter(left) == Counter(right)


def sqlite_path(roots: dict[str, Path], source: str, record: dict) -> Path:
    key = "SPIDER" if source == "SPIDER" else f"BIRD_{record['source_split'].upper()}"
    root = roots.get(key)
    if root is None:
        raise QueryFailure("missing_database", f"Ruta {key} sin configurar.")
    db = record["db_id"]
    root = root.resolve()
    path = (root / db / f"{db}.sqlite").resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise QueryFailure("missing_database", f"SQLite ausente: {path}")
    return path


SQLITE_READ_ACTIONS = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION,
                       sqlite3.SQLITE_RECURSIVE}


def sqlite_authorizer(action, arg1, arg2, database, trigger):
    if action not in SQLITE_READ_ACTIONS:
        return sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_FUNCTION and (arg2 or "").lower() == "load_extension":
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def run_sqlite(path: Path, sql: str, timeout_seconds: float, max_rows: int) -> QueryResult:
    deadline = time.monotonic() + timeout_seconds
    try:
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True,
                                     timeout=min(timeout_seconds, 1))) as conn:
            conn.text_factory = lambda data: data.decode("utf-8", errors="surrogateescape")
            conn.execute("PRAGMA query_only = ON")
            conn.execute("PRAGMA trusted_schema = OFF")
            conn.set_authorizer(sqlite_authorizer)
            conn.set_progress_handler(lambda: time.monotonic() >= deadline, 1000)
            cursor = conn.execute(sql)
            result = QueryResult(len(cursor.description), cursor.fetchmany(max_rows + 1))
    except sqlite3.Error as exc:
        kind = "timeout" if time.monotonic() >= deadline else "sqlite_error"
        raise QueryFailure(kind, str(exc)) from exc
    if time.monotonic() >= deadline:
        raise QueryFailure("timeout", "Tiempo de SQLite agotado.")
    if len(result.rows) > max_rows:
        raise QueryFailure("row_limit", f"El resultado supera {max_rows} filas.")
    return result


class CatastroDatabase:
    def __init__(self, dsn: str, timeout_seconds: float, max_rows: int):
        import psycopg

        self.driver = psycopg
        self.dsn = dsn
        self.timeout = timeout_seconds
        self.max_rows = max_rows
        with self.connect() as conn:
            is_safe, has_postgis, has_schema = conn.execute(
                """
                SELECT current_setting('transaction_read_only') = 'on'
                       AND NOT (rolsuper OR rolcreatedb OR rolcreaterole OR rolreplication OR rolbypassrls),
                       EXISTS (SELECT FROM pg_extension e JOIN pg_namespace n ON n.oid = e.extnamespace
                               WHERE e.extname = 'postgis' AND n.nspname = 'public'),
                       EXISTS (SELECT FROM pg_tables WHERE schemaname = %s)
                FROM pg_roles WHERE rolname = current_user
                """, (CATASTRO_PG_SCHEMA,)
            ).fetchone()
            if not is_safe or not has_postgis or not has_schema:
                raise QueryFailure("catastro_unavailable",
                                   "Se requiere rol de lectura sin privilegios administrativos, "
                                   "PostGIS en public y el esquema restaurado de Catastro.")
            if not conn.execute(
                f"SELECT EXISTS (SELECT 1 FROM {CATASTRO_PG_SCHEMA}.lc_predio)"
            ).fetchone()[0]:
                raise QueryFailure("catastro_unavailable", "lc_predio está vacía. Verifica la restauración.")
            self.server = {"postgresql": conn.info.server_version,
                           "postgis": conn.execute("SELECT public.postgis_lib_version()").fetchone()[0],
                           "psycopg": psycopg.__version__}

    def connect(self):
        conn = self.driver.connect(self.dsn, connect_timeout=5, application_name="text_to_sql_evaluation")
        try:
            conn.read_only = True
            self.set_timeout(conn, self.timeout)
            conn.execute(f"SET LOCAL search_path = pg_catalog, {CATASTRO_PG_SCHEMA}, public")
        except BaseException:
            conn.close()
            raise
        return conn

    @staticmethod
    def set_timeout(conn, seconds):
        conn.execute("SELECT set_config('statement_timeout', %s, true)",
                     (f"{max(1, int(seconds * 1000))}ms",))

    def run(self, sql: str) -> QueryResult:
        try:
            with self.connect() as conn:
                deadline = time.monotonic() + self.timeout
                with conn.cursor(name="text_to_sql_query") as cursor:
                    cursor.execute(sql)
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise QueryFailure("timeout", "Tiempo de PostgreSQL agotado.")
                    self.set_timeout(conn, remaining)
                    rows = cursor.fetchmany(self.max_rows + 1)
                    columns = len(cursor.description)
        except self.driver.errors.QueryCanceled as exc:
            raise QueryFailure("timeout", "Tiempo de PostgreSQL agotado.") from exc
        except self.driver.Error as exc:
            # Server SQLSTATE is useful without copying connection details or result data into exports.
            raise QueryFailure("postgres_error", exc.sqlstate or type(exc).__name__) from exc
        if len(rows) > self.max_rows:
            raise QueryFailure("row_limit", f"El resultado supera {self.max_rows} filas.")
        return QueryResult(columns, rows)


def evaluate_record(detail: dict, record: dict, dialect: str, execute):
    start = time.monotonic()
    try:
        gold_tree = read_query(record["sql_gold"], dialect)
        gold = execute(record["sql_gold"])
    except QueryFailure as exc:
        detail.update(status="pending_gold", error_type=exc.kind, error=str(exc))
        return
    finally:
        detail["gold_seconds"] = time.monotonic() - start

    detail.update(evaluable=True, status="prediction_failed")
    if record["status"] != "generated":
        detail.update(error_type=record["status"], error=record["error"])
        return
    start = time.monotonic()
    try:
        read_query(record["sql_generated"], dialect)
        result = execute(record["sql_generated"])
    except QueryFailure as exc:
        detail.update(error_type=exc.kind, error=str(exc))
        return
    finally:
        detail["prediction_seconds"] = time.monotonic() - start
    ordered = gold_tree.unnest().args.get("order") is not None
    match = equivalent(gold, result, ordered)
    detail.update(executable=True, equivalent=match, status="equivalent" if match else "different_result")


def metrics_for(manifest: dict, details: list[dict], backend: dict):
    total = len(details)
    counts = Counter(row["status"] for row in details)
    evaluable = sum(row["evaluable"] for row in details)
    equivalent_count = sum(row["equivalent"] for row in details)
    excluded = counts["excluded_context_length"]
    missing_inference = counts["pending_inference"]
    known_context = total - missing_inference
    timing = {}
    for phase in ("generation_seconds", "gold_seconds", "prediction_seconds"):
        values = [row[phase] for row in details if row.get(phase) is not None]
        timing[phase] = {"count": len(values), "total": sum(values),
                         "mean": sum(values) / len(values) if values else None}
    return {
        "run_id": manifest["run_id"], "source": manifest["source"], "split": manifest["split"],
        "use_evidence": manifest["use_evidence"], "comparison": COMPARISON, "backend": backend,
        "partition_size": manifest["partition_size"], "selected": total,
        "excluded_context_length": excluded, "context_admitted": known_context - excluded,
        "context_coverage": (known_context - excluded) / total,
        "context_coverage_complete": missing_inference == 0,
        "pending_inference": missing_inference, "pending_database": counts["pending_database"],
        "pending_gold": counts["pending_gold"],
        "pending_evaluation": counts["pending_database"] + counts["pending_gold"],
        "partial_selection": total < manifest["partition_size"],
        "partial_evaluation": evaluable < total, "partial_run": evaluable < manifest["partition_size"],
        "effectively_evaluable": evaluable, "executable": sum(row["executable"] for row in details),
        "equivalent": equivalent_count,
        "execution_accuracy": equivalent_count / evaluable if evaluable else None,
        "status_counts": dict(counts), "error_counts": dict(Counter(
            row["error_type"] for row in details if row.get("error_type"))), "timing": timing,
    }


def evaluate_run(run: Path, sqlite_roots=None, *, catastro_dsn: str | None = None):
    manifest = read_json(run / "manifest.json")
    if digest({key: value for key, value in manifest.items() if key != "run_id"}) != manifest["run_id"]:
        raise ValueError("El manifiesto de inferencia no coincide con el identificador congelado.")
    if manifest["evaluation_sha256"] != source_hash(Path(__file__)):
        raise ValueError("Usa la versión del evaluador registrada al iniciar la corrida.")
    predictions = prediction_records(run, manifest)
    limits = parse_eval_settings(manifest["evaluation"])
    source, split = manifest["source"], manifest["split"]
    catastro = source == "CATASTRO"
    dialect = "postgres" if catastro else "sqlite"
    backend = {"dialect": dialect, "limits": limits, "sqlglot": sqlglot.__version__}
    cat_db = None
    database_issue = "PostgreSQL/PostGIS de Catastro pendiente en el entorno local."
    if catastro and catastro_dsn and any(p["status"] != "excluded_context_length" for p in predictions.values()):
        try:
            import psycopg
        except ImportError:
            database_issue = "Instala requirements-catastro.txt."
        else:
            try:
                cat_db = CatastroDatabase(catastro_dsn, **limits)
                backend.update(cat_db.server)
            except QueryFailure as exc:
                database_issue = str(exc)
            except psycopg.Error as exc:
                database_issue = f"PostgreSQL no disponible: {exc.sqlstate or type(exc).__name__}."
    if not catastro:
        backend["sqlite_version"] = sqlite3.sqlite_version

    details = []
    for item in manifest["selected"]:
        record = predictions.get(item["example_id"])
        status = record["status"] if record else "pending_inference"
        detail = {**item, "source": source, "split": split, "status": status,
                  "evaluable": False, "executable": False, "equivalent": False}
        details.append(detail)
        if record is None:
            continue
        detail.update(input_tokens=record["input_tokens"], generation_seconds=record["generation_seconds"])
        if status == "excluded_context_length":
            detail["error"] = record["error"]
            continue
        try:
            if catastro:
                if cat_db is None:
                    raise QueryFailure("catastro_unavailable", database_issue)
                execute = cat_db.run
            else:
                path = sqlite_path(sqlite_roots or {}, source, record)
                evaluate_record(detail, record, dialect, lambda sql: run_sqlite(path, sql, **limits))
                continue
        except QueryFailure as exc:
            detail.update(status="pending_database", error_type=exc.kind, error=str(exc))
            continue
        evaluate_record(detail, record, dialect, execute)

    metrics = metrics_for(manifest, details, backend)
    write_text(run / "evaluation.jsonl", "".join(canonical_json(row) + "\n" for row in details))
    write_text(run / "exclusions.jsonl", "".join(canonical_json(row) + "\n" for row in details
                                                if row["status"] == "excluded_context_length"))
    write_json(run / "metrics.json", metrics)
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Evalúa el directorio de una corrida exportada.")
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--spider-db-dir", type=Path)
    parser.add_argument("--bird-dev-db-dir", type=Path)
    parser.add_argument("--bird-train-db-dir", type=Path)
    args = parser.parse_args()
    roots = {key: path for key, path in {
        "SPIDER": args.spider_db_dir, "BIRD_DEV": args.bird_dev_db_dir, "BIRD_TRAIN": args.bird_train_db_dir,
    }.items() if path is not None}
    metrics = evaluate_run(args.run_dir, roots, catastro_dsn=os.environ.get("CATASTRO_DSN"))
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
