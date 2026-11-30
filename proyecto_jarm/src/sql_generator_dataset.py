"""Build and audit one-row-per-question SQL generator datasets."""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

SPLIT_FILES = {
    "train": "train.jsonl",
    "validation": "validation.jsonl",
    "test": "test_internal.jsonl",
    "test_transfer": "catastro_transfer.jsonl",
}
TRAINABLE_SOURCES = {"SPIDER", "BIRD"}
ALLOWED_SOURCE_SPLITS = {
    "SPIDER": {"train", "validation"},
    "BIRD": {"train", "validation", "test"},
    "CATASTRO": {"test_transfer"},
}


def _canonical_hash(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _clean_optional(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    value = str(value)
    return value if value.strip() else None


def _json_scalar(value: Any) -> Any:
    if value is None or pd.isna(value):
        return None
    if hasattr(value, "item"):
        return value.item()
    return value


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def _validate_bird_split(master: pd.DataFrame, split_data: dict[str, Any]) -> None:
    bird = master[master.source == "BIRD"]
    actual_train = set(bird.loc[bird.split == "train", "db_id"].astype(str))
    actual_test = set(bird.loc[bird.split == "test", "db_id"].astype(str))
    expected_train = set(map(str, split_data.get("train_dbs", [])))
    expected_test = set(map(str, split_data.get("test_dbs", [])))
    if actual_train != expected_train:
        raise ValueError(
            "Las bases BIRD/train del maestro no coinciden con bird_db_split.json "
            f"(faltan={sorted(expected_train-actual_train)}, sobran={sorted(actual_train-expected_train)})."
        )
    if actual_test != expected_test:
        raise ValueError(
            "Las bases BIRD/test del maestro no coinciden con bird_db_split.json "
            f"(faltan={sorted(expected_test-actual_test)}, sobran={sorted(actual_test-expected_test)})."
        )


def build_sql_generator_dataset(
    master: pd.DataFrame,
    catalog: dict[str, dict],
    output_dir: Path,
    *,
    use_evidence: bool = False,
    bird_split: dict[str, Any] | Path | None = None,
) -> dict[str, Any]:
    """Write four JSONL partitions and a reproducibility/audit manifest.

    SQL gold is stored only in ``target``. ``input`` contains the question,
    complete schema, dialect, and optionally BIRD evidence. Schema linking is
    intentionally omitted from this first dataset version.
    """
    from src.baseline_data import full_schema

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    required = {"example_id", "source", "split", "source_split", "db_id", "schema_id",
                "dialect", "question", "sql_gold", "evidence"}
    missing_columns = required - set(master.columns)
    if missing_columns:
        raise ValueError(f"Faltan columnas requeridas en el maestro: {sorted(missing_columns)}")
    if master.example_id.isna().any() or master.example_id.duplicated().any():
        raise ValueError("example_id debe estar completo y ser único.")
    if master.question.isna().any() or master.sql_gold.isna().any():
        raise ValueError("Hay preguntas o SQL gold nulos.")
    if master.question.astype(str).str.strip().eq("").any() or master.sql_gold.astype(str).str.strip().eq("").any():
        raise ValueError("Hay preguntas o SQL gold vacíos.")
    if (~master.source.isin(ALLOWED_SOURCE_SPLITS)).any():
        raise ValueError("El maestro contiene una fuente no reconocida.")
    invalid_partitions = [
        (row.source, row.split) for row in master[["source", "split"]].drop_duplicates().itertuples(index=False)
        if row.split not in ALLOWED_SOURCE_SPLITS[row.source]
    ]
    if invalid_partitions:
        raise ValueError(f"Fuente/partición fuera del protocolo: {invalid_partitions}")

    if bird_split is not None:
        if isinstance(bird_split, (str, Path)):
            bird_path = Path(bird_split)
            split_data = json.loads(bird_path.read_text(encoding="utf-8"))
            bird_split_sha256 = hashlib.sha256(bird_path.read_bytes()).hexdigest()
        else:
            split_data = bird_split
            bird_split_sha256 = _canonical_hash(split_data)
        _validate_bird_split(master, split_data)
    else:
        split_data = None
        bird_split_sha256 = None

    split_dbs: dict[str, dict[str, set[str]]] = defaultdict(dict)
    for (source_name, split_name), frame in master.groupby(["source", "split"]):
        split_dbs[source_name][split_name] = set(frame.db_id.astype(str))
    for source_name, partitions in split_dbs.items():
        names = list(partitions)
        for i, left in enumerate(names):
            for right in names[i + 1:]:
                overlap = partitions[left] & partitions[right]
                if overlap:
                    raise ValueError(f"Bases compartidas entre {source_name}/{left} y {right}: {sorted(overlap)}")

    missing_schemas = sorted(set(master.schema_id.astype(str)) - set(catalog))
    if missing_schemas:
        raise ValueError(f"Esquemas ausentes del catálogo: {missing_schemas[:20]}")
    for row in master[["schema_id", "dialect"]].drop_duplicates().itertuples(index=False):
        schema = catalog[str(row.schema_id)]
        if schema.get("dialect") != row.dialect:
            raise ValueError(f"Dialect inconsistente para {row.schema_id}: {row.dialect} vs {schema.get('dialect')}")

    schema_cache: dict[str, str] = {}
    records: dict[str, list[dict[str, Any]]] = {key: [] for key in SPLIT_FILES}
    optional_metadata = ["difficulty", "source_file", "source_index", "schema_reference",
                         "is_duplicate_question_sql", "duplicate_group_id"]
    ordered_master = master.sort_values("example_id")
    for row in ordered_master.itertuples(index=False):
        values = row._asdict()
        split = values["split"]
        if split not in records:
            raise ValueError(f"Partición no contemplada: {split}")
        schema_id = str(values["schema_id"])
        if schema_id not in schema_cache:
            full = full_schema(catalog[schema_id])
            if not isinstance(full, str) or not full.strip():
                raise ValueError(f"Esquema serializado vacío: {schema_id}")
            schema_cache[schema_id] = full
        evidence = _clean_optional(values.get("evidence")) if use_evidence and values["source"] == "BIRD" else None
        record = {
            "example_id": str(values["example_id"]),
            "source": str(values["source"]),
            "split": "test_internal" if split == "test" else str(split),
            "source_split": str(values["source_split"]),
            "db_id": str(values["db_id"]),
            "schema_id": schema_id,
            "input": {
                "dialect": str(values["dialect"]),
                "question": str(values["question"]),
                "schema": schema_cache[schema_id],
                "evidence": evidence,
            },
            "target": str(values["sql_gold"]),
        }
        for key in optional_metadata:
            if key in values:
                record[key] = _json_scalar(values[key])
        records[split].append(record)

    # Detect overlaps by database using the emitted split names as a final protocol check.
    emitted_db_sets: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    files: dict[str, dict[str, Any]] = {}
    for split, filename in SPLIT_FILES.items():
        path = output_dir / filename
        rows = records[split]
        _write_jsonl(path, rows)
        sources: dict[str, int] = defaultdict(int)
        for row in rows:
            sources[row["source"]] += 1
            emitted_db_sets[row["source"]][row["split"]].add(row["db_id"])
        files[filename] = {
            "path": filename,
            "n_examples": len(rows),
            "n_databases": len({row["db_id"] for row in rows}),
            "n_schemas": len({row["schema_id"] for row in rows}),
            "n_duplicate_examples": sum(bool(row.get("is_duplicate_question_sql")) for row in rows),
            "n_with_evidence": sum(bool(row["input"]["evidence"]) for row in rows),
            "sources": dict(sorted(sources.items())),
            "example_ids_sha256": _canonical_hash([row["example_id"] for row in rows]),
            "records_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    for source_name, partitions in emitted_db_sets.items():
        names = list(partitions)
        for i, left in enumerate(names):
            for right in names[i + 1:]:
                if partitions[left] & partitions[right]:
                    raise ValueError(f"Salida comparte bases entre {source_name}/{left} y {right}.")

    all_ids = [r["example_id"] for rows in records.values() for r in rows]
    master_fingerprint = hashlib.sha256(
        ordered_master.to_json(orient="records", force_ascii=False, date_format="iso").encode("utf-8")
    ).hexdigest()
    schema_fingerprint = _canonical_hash(catalog)
    manifest = {
        "dataset_version": "sql_generator_v1",
        "prompt_input_version": "full_schema_no_schema_linking_v1",
        "use_evidence": use_evidence,
        "schema_linking_in_input": False,
        "gold_sql_field": "target",
        "trainable_sources": sorted(TRAINABLE_SOURCES),
        "split_mapping": {"master.test": "test_internal"},
        "n_examples": len(all_ids),
        "n_schemas": len(schema_cache),
        "unique_example_ids": len(set(all_ids)),
        "master_sha256": master_fingerprint,
        "schema_catalog_sha256": schema_fingerprint,
        "bird_db_split_sha256": bird_split_sha256,
        "bird_reserved_test_databases": sorted(split_data.get("test_dbs", [])) if split_data else None,
        "files": files,
        "protocol": [
            "SQL gold appears only in target, never in input.",
            "Catastro is reserved for test_transfer.",
            "BIRD train/test databases are checked against the persisted split when supplied.",
            "Database identifiers do not overlap between partitions within each source.",
            "Duplicate question-SQL records are retained and marked when source metadata is available.",
            "Schema linking is omitted from this first generator dataset.",
            "Raw inputs are read-only; outputs are written under output_dir.",
        ],
    }
    if len(set(all_ids)) != len(all_ids):
        raise ValueError("Se detectaron example_id repetidos entre particiones.")
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return manifest
