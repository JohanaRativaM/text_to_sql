"""Chat-template formatting and context-length auditing for SQL SFT."""
from __future__ import annotations

import json
import math
import statistics
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Iterable

from src.baseline_inference import messages_for

IGNORE_INDEX = -100


def _ids(value: Any) -> list[int]:
    """Normalize list, tensor, or BatchEncoding output to one flat ID list."""
    # Transformers releases differ in whether apply_chat_template returns a
    # list, a mapping, or a BatchEncoding object even when return_dict=False.
    if hasattr(value, "input_ids"):
        value = value.input_ids
    elif isinstance(value, Mapping) or hasattr(value, "keys"):
        keys = value.keys()
        if "input_ids" not in keys:
            raise ValueError(f"La salida del chat template no contiene input_ids: {list(keys)}")
        value = value["input_ids"]
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, tuple):
        value = list(value)
    if value and isinstance(value[0], list):
        if len(value) != 1:
            raise ValueError("Se esperaba una sola secuencia tokenizada.")
        value = value[0]
    try:
        return [int(token_id) for token_id in value]
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"No se pudo extraer una lista de token IDs del resultado {type(value).__name__}."
        ) from exc


def training_messages(record: dict, *, use_evidence: bool = False) -> list[dict[str, str]]:
    """Build the same system/user prompt used by the SQL baseline."""
    model_input = record["input"]
    evidence = model_input.get("evidence") if use_evidence else None
    return messages_for(
        question=model_input["question"],
        dialect=model_input["dialect"],
        schema=model_input["schema"],
        evidence=evidence,
    )


def format_sft_record(
    record: dict,
    tokenizer,
    *,
    use_evidence: bool = False,
    max_sequence_length: int | None = None,
) -> dict[str, Any]:
    """Tokenize one record and mask all prompt tokens in the causal-LM labels.

    No truncation is applied. If the full prompt+answer exceeds the supplied
    context limit, the record is marked ``eligible=False`` for the caller to
    exclude explicitly or handle with a separately versioned pruning policy.
    """
    if "target" not in record or not str(record["target"]).strip():
        raise ValueError(f"Target SQL ausente para {record.get('example_id', '<sin id>')}.")
    messages = training_messages(record, use_evidence=use_evidence)
    prompt_ids = _ids(tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=False,
    ))
    conversation = [*messages, {"role": "assistant", "content": str(record["target"])}]
    full_ids = _ids(tokenizer.apply_chat_template(
        conversation,
        tokenize=True,
        add_generation_prompt=False,
        return_dict=False,
    ))
    if len(full_ids) <= len(prompt_ids) or full_ids[:len(prompt_ids)] != prompt_ids:
        raise ValueError(
            "El chat template no conserva como prefijo el prompt de generación; "
            "se detiene para evitar enmascarar tokens incorrectos."
        )
    target_ids = full_ids[len(prompt_ids):]
    labels = [IGNORE_INDEX] * len(prompt_ids) + target_ids
    total_tokens = len(full_ids)
    eligible = max_sequence_length is None or total_tokens <= max_sequence_length
    return {
        "example_id": record.get("example_id"),
        "input_ids": full_ids,
        "attention_mask": [1] * total_tokens,
        "labels": labels,
        "prompt_tokens": len(prompt_ids),
        "target_tokens": len(target_ids),
        "total_tokens": total_tokens,
        "max_sequence_length": max_sequence_length,
        "eligible": eligible,
    }



def collate_sft_records(examples: list[dict[str, Any]], tokenizer):
    """Right-pad a batch and mask padding labels so it contributes no loss."""
    import torch

    if not examples:
        raise ValueError("El lote no puede estar vacío.")
    if tokenizer.pad_token_id is None:
        raise ValueError("El tokenizer necesita pad_token_id para formar lotes.")
    width = max(len(example["input_ids"]) for example in examples)
    if any(len(example["labels"]) != len(example["input_ids"]) for example in examples):
        raise ValueError("input_ids y labels deben tener la misma longitud en cada ejemplo.")

    batch_ids, batch_masks, batch_labels = [], [], []
    for example in examples:
        padding = width - len(example["input_ids"])
        batch_ids.append(example["input_ids"] + [tokenizer.pad_token_id] * padding)
        batch_masks.append(example.get("attention_mask", [1] * len(example["input_ids"])) + [0] * padding)
        batch_labels.append(example["labels"] + [IGNORE_INDEX] * padding)
    return {
        "input_ids": torch.tensor(batch_ids, dtype=torch.long),
        "attention_mask": torch.tensor(batch_masks, dtype=torch.long),
        "labels": torch.tensor(batch_labels, dtype=torch.long),
    }

def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"JSON inválido en {path}, línea {line_number}: {exc}") from exc


def audit_jsonl_lengths(
    path: Path,
    tokenizer,
    *,
    max_sequence_length: int,
    use_evidence: bool = False,
    max_examples: int | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Return aggregate and per-example lengths without truncating records."""
    path = Path(path)
    details: list[dict[str, Any]] = []
    for record in read_jsonl(path):
        if max_examples is not None and len(details) >= max_examples:
            break
        formatted = format_sft_record(
            record,
            tokenizer,
            use_evidence=use_evidence,
            max_sequence_length=max_sequence_length,
        )
        details.append({
            "example_id": formatted["example_id"],
            "source": record.get("source"),
            "split": record.get("split"),
            "db_id": record.get("db_id"),
            "prompt_tokens": formatted["prompt_tokens"],
            "target_tokens": formatted["target_tokens"],
            "total_tokens": formatted["total_tokens"],
            "max_sequence_length": max_sequence_length,
            "eligible": formatted["eligible"],
        })
    totals = [row["total_tokens"] for row in details]
    prompts = [row["prompt_tokens"] for row in details]
    targets = [row["target_tokens"] for row in details]
    ordered = sorted(totals)
    p95 = ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)] if ordered else None
    summary = {
        "file": path.name,
        "n_examples": len(details),
        "max_sequence_length": max_sequence_length,
        "over_limit": sum(not row["eligible"] for row in details),
        "coverage_within_limit": (sum(row["eligible"] for row in details) / len(details)) if details else None,
        "prompt_tokens_mean": statistics.fmean(prompts) if prompts else None,
        "target_tokens_mean": statistics.fmean(targets) if targets else None,
        "total_tokens_median": statistics.median(totals) if totals else None,
        "total_tokens_p95": p95,
        "total_tokens_max": max(totals) if totals else None,
        "max_example_id": max(details, key=lambda x: x["total_tokens"])["example_id"] if details else None,
    }
    return summary, details
