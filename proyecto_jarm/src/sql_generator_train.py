"""QLoRA supervised fine-tuning helpers for the SQL generator."""
from __future__ import annotations

import hashlib
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from src.sql_generator_format import (
    collate_sft_records,
    format_sft_record,
    read_jsonl,
)


def _sha_ids(rows: list[dict[str, Any]]) -> str:
    payload = "\n".join(row["example_id"] for row in rows).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _stratified_sample(rows: list[dict[str, Any]], n: int, seed: int) -> list[dict[str, Any]]:
    if n <= 0 or n > len(rows):
        raise ValueError(f"Tamaño de muestra inválido: {n} para {len(rows)} filas.")
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row["source"]].append(row)
    names = sorted(groups)
    exact = {name: n * len(groups[name]) / len(rows) for name in names}
    quotas = {name: math.floor(exact[name]) for name in names}
    remainder = n - sum(quotas.values())
    for name in sorted(names, key=lambda key: (-(exact[key] - quotas[key]), key))[:remainder]:
        quotas[name] += 1
    selected = []
    for index, name in enumerate(names):
        rng = random.Random(seed + index)
        selected.extend(rng.sample(groups[name], quotas[name]))
    random.Random(seed).shuffle(selected)
    return selected


def select_pilot_data(
    train_path: Path,
    validation_path: Path,
    *,
    n_train: int = 64,
    n_validation: int = 32,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Sample fixed, source-stratified train/validation rows; never read test."""
    train_pool = list(read_jsonl(train_path))
    validation_pool = list(read_jsonl(validation_path))
    train_rows = _stratified_sample(train_pool, n_train, seed)
    validation_rows = _stratified_sample(validation_pool, n_validation, seed + 1)
    train_ids = {row["example_id"] for row in train_rows}
    validation_ids = {row["example_id"] for row in validation_rows}
    if train_ids & validation_ids:
        raise ValueError("El piloto comparte example_id entre train y validation.")
    selected = {
        "seed": seed,
        "train": {
            "n": len(train_rows),
            "sources": _source_counts(train_rows),
            "example_ids_sha256": _sha_ids(train_rows),
            "example_ids": [row["example_id"] for row in train_rows],
        },
        "validation": {
            "n": len(validation_rows),
            "sources": _source_counts(validation_rows),
            "example_ids_sha256": _sha_ids(validation_rows),
            "example_ids": [row["example_id"] for row in validation_rows],
        },
    }
    return train_rows, validation_rows, selected


def _source_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for row in rows:
        counts[row["source"]] += 1
    return dict(sorted(counts.items()))


def encode_sft_data(
    train_rows: list[dict[str, Any]],
    validation_rows: list[dict[str, Any]],
    tokenizer,
    *,
    max_sequence_length: int = 8192,
    use_evidence: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Format supervised examples; fail rather than silently truncate."""
    encoded = []
    for partition, rows in (("train", train_rows), ("validation", validation_rows)):
        partition_encoded = []
        for row in rows:
            item = format_sft_record(
                row,
                tokenizer,
                use_evidence=use_evidence,
                max_sequence_length=max_sequence_length,
            )
            if not item["eligible"]:
                raise ValueError(
                    f"{partition} supera {max_sequence_length} tokens: "
                    f"{item['example_id']} ({item['total_tokens']}). No se truncó."
                )
            partition_encoded.append(item)
        encoded.append(partition_encoded)
    return encoded[0], encoded[1]


def load_qlora_model(settings: dict[str, Any], tokenizer=None):
    """Load fixed base in NF4 and attach trainable LoRA adapters."""
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available() or torch.version.cuda is None:
        raise RuntimeError("El piloto QLoRA requiere una GPU NVIDIA con CUDA.")
    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(
            settings["model_id"], revision=settings["revision"], verbose=False
        )
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token is None:
            raise ValueError("El tokenizer no define pad_token_id ni eos_token.")
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model_config = AutoConfig.from_pretrained(settings["model_id"], revision=settings["revision"])
    # Newer Transformers/Qwen config combinations may omit this attribute.
    model_config.pad_token_id = tokenizer.pad_token_id
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    model = AutoModelForCausalLM.from_pretrained(
        settings["model_id"],
        revision=settings["revision"],
        config=model_config,
        dtype=compute_dtype,
        quantization_config=quantization,
        device_map={"": 0},
        use_safetensors=True,
    )
    model.config.use_cache = False
    model.generation_config.pad_token_id = tokenizer.pad_token_id
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    target_modules = settings["target_modules"]
    available_leaf_names = {name.rsplit(".", 1)[-1] for name, _ in model.named_modules()}
    missing_targets = [name for name in target_modules if name not in available_leaf_names]
    if missing_targets:
        raise ValueError(f"El modelo no tiene los módulos LoRA esperados: {missing_targets}")
    torch.manual_seed(settings["seed"])
    lora_config = LoraConfig(
        task_type="CAUSAL_LM",
        r=settings["rank"],
        lora_alpha=settings["alpha"],
        lora_dropout=settings["dropout"],
        target_modules=target_modules,
        bias="none",
        init_lora_weights="gaussian",
    )
    model = get_peft_model(model, lora_config)
    trainable = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    if not trainable or not all("lora_" in name for name in trainable):
        raise RuntimeError("Se esperaban únicamente parámetros LoRA entrenables.")
    model.print_trainable_parameters()
    return model, tokenizer, compute_dtype


def _batch_count(batch, torch) -> int:
    return int((batch["labels"][:, 1:] != -100).sum().item())


def _response_nll(model, encoded, tokenizer, batch_size, device, compute_dtype):
    import torch
    from torch.utils.data import DataLoader

    model.eval()
    loader = DataLoader(
        encoded,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=lambda rows: collate_sft_records(rows, tokenizer),
        num_workers=0,
    )
    total_loss, total_tokens = 0.0, 0
    with torch.inference_mode():
        for batch in loader:
            token_count = _batch_count(batch, torch)
            batch = {key: value.to(device) for key, value in batch.items()}
            with torch.autocast(device_type="cuda", dtype=compute_dtype):
                loss = model(**batch).loss
            if not torch.isfinite(loss):
                raise FloatingPointError("NLL no finita durante validation.")
            total_loss += float(loss.item()) * token_count
            total_tokens += token_count
    if total_tokens == 0:
        raise ValueError("Validation no contiene tokens supervisados.")
    return total_loss / total_tokens


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def train_qlora(
    model,
    tokenizer,
    train_encoded: list[dict[str, Any]],
    validation_encoded: list[dict[str, Any]],
    *,
    settings: dict[str, Any],
    run_dir: Path,
    compute_dtype,
) -> dict[str, Any]:
    """Train QLoRA and keep the epoch with lowest response-only validation NLL."""
    import torch
    import bitsandbytes as bnb
    from torch.utils.data import DataLoader

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda:0")
    optimizer_cls = getattr(bnb.optim, "PagedAdamW32bit", None)
    if optimizer_cls is None:
        raise RuntimeError("bitsandbytes no ofrece PagedAdamW32bit en esta versión.")
    optimizer = optimizer_cls(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=settings["learning_rate"],
        weight_decay=settings["weight_decay"],
    )
    loader = DataLoader(
        train_encoded,
        batch_size=settings["per_device_batch_size"],
        shuffle=True,
        collate_fn=lambda rows: collate_sft_records(rows, tokenizer),
        generator=torch.Generator().manual_seed(settings["seed"]),
        num_workers=0,
    )
    if not len(loader):
        raise ValueError("Train está vacío.")
    scaler = torch.amp.GradScaler("cuda", enabled=compute_dtype == torch.float16)
    history = []
    best_validation_nll = float("inf")
    best_state = None
    start = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    for epoch in range(1, settings["epochs"] + 1):
        model.train()
        iterator = iter(loader)
        n_batches = len(loader)
        epoch_loss, epoch_tokens = 0.0, 0
        for group_start in range(0, n_batches, settings["gradient_accumulation_steps"]):
            group_size = min(settings["gradient_accumulation_steps"], n_batches - group_start)
            group = [next(iterator) for _ in range(group_size)]
            group_tokens = sum(_batch_count(batch, torch) for batch in group)
            if group_tokens == 0:
                raise ValueError("Microlote sin tokens supervisados.")
            optimizer.zero_grad(set_to_none=True)
            group_loss = 0.0
            for batch in group:
                token_count = _batch_count(batch, torch)
                batch = {key: value.to(device) for key, value in batch.items()}
                with torch.autocast(device_type="cuda", dtype=compute_dtype):
                    loss = model(**batch).loss
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Loss no finita en epoch {epoch}.")
                scaler.scale(loss * token_count / group_tokens).backward()
                group_loss += float(loss.detach().item()) * token_count
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(
                [parameter for parameter in model.parameters() if parameter.requires_grad], 1.0
            )
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            epoch_loss += group_loss
            epoch_tokens += group_tokens
            step_number = group_start // settings["gradient_accumulation_steps"] + 1
            log_every = max(1, int(settings.get("log_every_steps", 25)))
            if step_number % log_every == 0 or group_start + group_size == n_batches:
                print(
                    f"epoch {epoch}/{settings['epochs']} | "
                    f"step {step_number}/{math.ceil(n_batches / settings['gradient_accumulation_steps'])} | "
                    f"train NLL {group_loss / group_tokens:.4f} | grad norm {float(grad_norm):.3f}",
                    flush=True,
                )

        train_nll = epoch_loss / epoch_tokens
        validation_nll = _response_nll(
            model,
            validation_encoded,
            tokenizer,
            settings["validation_batch_size"],
            device,
            compute_dtype,
        )
        row = {"epoch": epoch, "train_response_nll": train_nll, "validation_response_nll": validation_nll}
        history.append(row)
        _write_json(run_dir / "epoch_metrics.json", history)
        print("Validation:", row, flush=True)
        if validation_nll < best_validation_nll:
            best_validation_nll = validation_nll
            best_state = {
                name: parameter.detach().cpu().clone()
                for name, parameter in model.named_parameters()
                if parameter.requires_grad
            }

    if best_state is None:
        raise RuntimeError("No se guardó ningún estado LoRA seleccionado.")
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name in best_state:
                parameter.copy_(best_state[name].to(parameter.device))
    selected_nll = _response_nll(
        model,
        validation_encoded,
        tokenizer,
        settings["validation_batch_size"],
        device,
        compute_dtype,
    )
    if not math.isclose(selected_nll, best_validation_nll, rel_tol=1e-4, abs_tol=1e-5):
        raise RuntimeError("El estado LoRA restaurado no coincide con la mejor NLL de validation.")

    adapter_dir = run_dir / "adapter"
    model.save_pretrained(adapter_dir, safe_serialization=True)
    tokenizer.save_pretrained(adapter_dir)
    elapsed = time.perf_counter() - start
    result = {
        "best_validation_response_nll": best_validation_nll,
        "best_epoch": min(history, key=lambda row: row["validation_response_nll"])["epoch"],
        "history": history,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "adapter_dir": str(adapter_dir),
        "training_seconds": elapsed,
        "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None,
    }
    _write_json(run_dir / "training_result.json", result)
    return result


def generate_pilot_samples(model, tokenizer, rows, *, max_new_tokens: int = 256, n: int = 5, use_evidence: bool = False):
    """Greedy generations for qualitative inspection only (not a metric)."""
    import torch
    from src.baseline_inference import messages_for

    model.eval()
    device = torch.device("cuda:0")
    outputs = []
    for row in rows[:n]:
        model_input = row["input"]
        messages = messages_for(
            model_input["question"],
            model_input["dialect"],
            model_input["schema"],
            model_input.get("evidence") if use_evidence else None,
        )
        encoded = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(device)
        with torch.inference_mode():
            generated = model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                num_beams=1,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
            )
        new_tokens = generated[0, encoded["input_ids"].shape[-1]:]
        outputs.append({
            "example_id": row["example_id"],
            "source": row["source"],
            "db_id": row["db_id"],
            "question": model_input["question"],
            "gold_sql": row["target"],
            "sql_generated": tokenizer.decode(new_tokens, skip_special_tokens=True).strip(),
            "output_tokens": int(new_tokens.numel()),
        })
    return outputs


# Backward-compatible names for the original small pilot notebook.
encode_pilot_data = encode_sft_data
train_qlora_pilot = train_qlora
