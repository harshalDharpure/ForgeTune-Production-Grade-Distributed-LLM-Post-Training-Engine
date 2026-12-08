"""Transformers Trainer integration for explicitly budgeted pretrained SFT."""
from __future__ import annotations
import json
import hashlib
import os
from pathlib import Path
import torch
from forgetune.data.pipeline import atomic_write, verify
from forgetune.trainers.tiny import read_rows


def train_hf(cfg, resume=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer, TrainingArguments, set_seed
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        raise ValueError("distributed execution is not yet supported by this trainer")
    required = {"model", "revision", "dataset", "output", "max_steps"}
    if not required.issubset(cfg):
        raise ValueError(f"missing fields: {sorted(required - cfg.keys())}")
    if not isinstance(cfg["max_steps"], int) or cfg["max_steps"] <= 0:
        raise ValueError("max_steps must be a positive explicit compute budget")
    mode = cfg.get("method", "lora")
    if mode not in ("full", "lora", "dora", "qlora"):
        raise ValueError("method must be full, lora, dora or qlora")
    if cfg.get("require_cuda", False) and not torch.cuda.is_available():
        raise ValueError("CUDA required by configuration but unavailable")
    if mode == "qlora" and not torch.cuda.is_available():
        raise ValueError("QLoRA requires CUDA and bitsandbytes")
    seed = cfg.get("seed", 42)
    set_seed(seed)
    manifest = verify(Path(cfg["dataset"]))
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"], revision=cfg["revision"], trust_remote_code=False)
    if tokenizer.eos_token_id is None:
        raise ValueError("tokenizer must have an EOS token")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model_args = {"revision": cfg["revision"], "trust_remote_code": False}
    if mode == "qlora":
        model_args["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
        model_args["device_map"] = {"": torch.cuda.current_device()}
    model = AutoModelForCausalLM.from_pretrained(cfg["model"], **model_args)
    if mode != "full":
        if mode == "qlora":
            model = prepare_model_for_kbit_training(model)
        model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", r=cfg.get("lora_rank", 8), lora_alpha=cfg.get("lora_alpha", 16),
            lora_dropout=cfg.get("lora_dropout", 0.0), target_modules=cfg.get("target_modules", ["q_proj", "v_proj"]), use_dora=mode == "dora"))
    max_length = cfg.get("max_length", 512)
    if not isinstance(max_length, int) or max_length < 2:
        raise ValueError("max_length must be at least 2")
    def encode(row):
        def ids(text):
            return tokenizer.encode(text, add_special_tokens=False)
        if "text" in row:
            tokens = ids(row["text"])[:max_length - 1] + [tokenizer.eos_token_id]
            labels = tokens.copy()
        else:
            prefix = ids("User: " + row["prompt"] + "\nAssistant: ")
            answer = (ids(row["completion"]) + [tokenizer.eos_token_id])[:max_length - 1]
            answer[-1] = tokenizer.eos_token_id
            prefix = prefix[-(max_length - len(answer)):]
            tokens = prefix + answer
            labels = [-100] * len(prefix) + answer
        if len(tokens) < 2 or not any(x != -100 for x in labels[1:]):
            raise ValueError("example has no supervised shifted tokens")
        return {"input_ids": tokens, "labels": labels}
    train_rows = [encode(r) for r in read_rows(Path(cfg["dataset"]), "train")]
    validation_rows = [encode(r) for r in read_rows(Path(cfg["dataset"]), "validation")]
    if not train_rows or not validation_rows:
        raise ValueError("nonempty training and validation splits are required")
    def collate(rows):
        size = max(len(r["input_ids"]) for r in rows)
        return {"input_ids": torch.tensor([r["input_ids"] + [tokenizer.pad_token_id] * (size - len(r["input_ids"])) for r in rows]),
                "attention_mask": torch.tensor([[1] * len(r["input_ids"]) + [0] * (size - len(r["input_ids"])) for r in rows]),
                "labels": torch.tensor([r["labels"] + [-100] * (size - len(r["labels"])) for r in rows])}
    args = TrainingArguments(output_dir=cfg["output"], max_steps=cfg["max_steps"], seed=seed, data_seed=seed,
        per_device_train_batch_size=cfg.get("batch_size", 1), per_device_eval_batch_size=1,
        gradient_accumulation_steps=cfg.get("accumulation", 1), learning_rate=cfg.get("learning_rate", 2e-4),
        logging_steps=1, save_strategy="steps", save_steps=cfg.get("save_steps", 1), eval_strategy="steps",
        eval_steps=cfg.get("eval_steps", 1), report_to="none", remove_unused_columns=False,
        gradient_checkpointing=cfg.get("gradient_checkpointing", False), label_names=["labels"])
    trainer = Trainer(model=model, args=args, train_dataset=train_rows, eval_dataset=validation_rows, data_collator=collate)
    output = Path(cfg["output"])
    output.mkdir(parents=True, exist_ok=True)
    model_files = {}
    model_path = Path(cfg["model"])
    if model_path.is_dir():
        for path in sorted(model_path.iterdir()):
            if path.is_file() and (path.suffix in (".json", ".safetensors") or path.name in ("merges.txt", "vocab.json")):
                sha = hashlib.sha256()
                with path.open("rb") as f:
                    for chunk in iter(lambda: f.read(1024 * 1024), b""):
                        sha.update(chunk)
                model_files[path.name] = sha.hexdigest()
    run_manifest = {"config": cfg, "dataset_files": manifest["files"], "model_revision": cfg["revision"], "tokenizer_revision": cfg["revision"], "local_model_files": model_files}
    manifest_path = output / "run_manifest.json"
    if resume:
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        if old["dataset_files"] != manifest["files"] or old.get("local_model_files") != model_files or old["config"] != cfg:
            raise ValueError("resume configuration or dataset differs")
    atomic_write(manifest_path, json.dumps(run_manifest, indent=2, sort_keys=True) + "\n")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    trainer.train(resume_from_checkpoint=str(resume) if resume else None)
    metrics = trainer.evaluate()
    metrics["device"] = str(trainer.args.device)
    if trainer.args.device.type == "cuda":
        metrics["gpu_name"] = torch.cuda.get_device_name(trainer.args.device)
        metrics["peak_gpu_memory_bytes"] = torch.cuda.max_memory_allocated(trainer.args.device)
    trainer.save_model(str(output / "final"))
    tokenizer.save_pretrained(str(output / "final"))
    atomic_write(output / "evaluation.json", json.dumps(metrics, indent=2, sort_keys=True) + "\n")
    return metrics
