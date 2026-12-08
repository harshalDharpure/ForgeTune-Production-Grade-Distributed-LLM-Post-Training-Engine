"""Bounded, reproducible CPU-sized causal language model experiments.

This educational byte model is randomly initialized; it is not a pretrained LLM.
"""
from __future__ import annotations
import hashlib
import json
import math
import os
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from forgetune.adapters.lora import LoRALinear
from forgetune.data.pipeline import atomic_write, verify
from forgetune.losses.core import causal_loss_sum
from forgetune.trainers.native import accumulated_step


class TinyLM(nn.Module):
    def __init__(self, width=32, heads=4, layers=1, max_length=256, lora_rank=0):
        super().__init__()
        self.max_length = max_length
        self.embedding = nn.Embedding(258, width, padding_idx=0)
        self.position = nn.Embedding(max_length, width)
        block = nn.TransformerEncoderLayer(width, heads, width * 4, dropout=0.0, batch_first=True, activation="gelu")
        self.transformer = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.output = nn.Linear(width, 258)
        if lora_rank:
            self.requires_grad_(False)
            self.output = LoRALinear(self.output, lora_rank, lora_rank * 2)

    def forward(self, input_ids, attention_mask):
        length = input_ids.shape[1]
        if length > self.max_length:
            raise ValueError("sequence exceeds model context")
        x = self.embedding(input_ids) + self.position(torch.arange(length, device=input_ids.device))
        causal = torch.triu(torch.ones(length, length, device=input_ids.device, dtype=torch.bool), diagonal=1)
        x = self.transformer(x, mask=causal, src_key_padding_mask=~attention_mask.bool())
        return SimpleNamespace(logits=self.output(x))


def encode(row, max_length):
    def byte_ids(text):
        return [x + 1 for x in text.encode("utf-8")]
    if "text" in row:
        ids = byte_ids(row["text"])[:max_length - 1] + [257]
        labels = ids.copy()
    else:
        prefix = byte_ids("User: " + row["prompt"] + "\nAssistant: ")
        response = byte_ids(row["completion"]) + [257]
        # Preserve a response token and EOS by truncating prompt from the left.
        response = response[:max_length - 1]
        if response[-1] != 257:
            response[-1] = 257
        prefix = prefix[-(max_length - len(response)):]
        ids = prefix + response
        labels = [-100] * len(prefix) + response
    if len(ids) < 2 or not any(x != -100 for x in labels[1:]):
        raise ValueError("example has no supervised shifted tokens")
    return ids, labels


def collate(rows, max_length, device):
    encoded = [encode(row, max_length) for row in rows]
    size = max(len(x[0]) for x in encoded)
    ids, labels, mask = [], [], []
    for tokens, targets in encoded:
        padding = size - len(tokens)
        ids.append(tokens + [0] * padding)
        labels.append(targets + [-100] * padding)
        mask.append([1] * len(tokens) + [0] * padding)
    return {"input_ids": torch.tensor(ids, device=device), "labels": torch.tensor(labels, device=device), "attention_mask": torch.tensor(mask, device=device)}


def save_checkpoint(path, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".checkpoint-")
    os.close(fd)
    try:
        with open(tmp, "wb") as f:
            torch.save(state, f)
            f.flush()
            os.fsync(f.fileno())
        checksum = hashlib.sha256(Path(tmp).read_bytes()).hexdigest()
        os.replace(tmp, path)
        atomic_write(path.with_suffix(path.suffix + ".sha256"), checksum + "\n")
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def load_checkpoint(path):
    expected = path.with_suffix(path.suffix + ".sha256").read_text(encoding="utf-8").strip()
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("checkpoint integrity check failed")
    return torch.load(path, map_location="cpu", weights_only=True)


def settings(config):
    defaults = {"seed": 42, "max_length": 128, "width": 32, "heads": 4, "layers": 1,
                "lora_rank": 0, "batch_size": 1, "accumulation": 1, "learning_rate": 0.001,
                "max_grad_norm": 1.0, "steps": 2, "device": "cpu"}
    unknown = set(config) - set(defaults) - {"dataset", "output"}
    if unknown:
        raise ValueError(f"unknown config fields: {sorted(unknown)}")
    defaults.update(config)
    for key in ("dataset", "output"):
        if not isinstance(defaults.get(key), str) or not defaults[key]:
            raise ValueError(f"{key} is required")
    for key in ("max_length", "width", "heads", "layers", "batch_size", "accumulation", "steps"):
        if not isinstance(defaults[key], int) or defaults[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if defaults["max_length"] < 2 or defaults["width"] % defaults["heads"] or not isinstance(defaults["lora_rank"], int) or defaults["lora_rank"] < 0:
        raise ValueError("invalid model dimensions")
    if defaults["learning_rate"] <= 0 or defaults["max_grad_norm"] <= 0:
        raise ValueError("learning rate and gradient norm must be positive")
    if defaults["device"] not in ("cpu", "cuda"):
        raise ValueError("device must be cpu or cuda")
    return defaults


def read_rows(dataset, split):
    return [json.loads(line) for line in (dataset / (split + ".jsonl")).read_text(encoding="utf-8").splitlines() if line.strip()]


def train(config, resume=None):
    cfg = settings(config)
    dataset = Path(cfg["dataset"])
    manifest = verify(dataset)
    rows = read_rows(dataset, "train")
    if not rows:
        raise ValueError("training split is empty")
    torch.manual_seed(cfg["seed"])
    device = torch.device(cfg["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    model = TinyLM(cfg["width"], cfg["heads"], cfg["layers"], cfg["max_length"], cfg["lora_rank"]).to(device)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=cfg["learning_rate"])
    step = 0
    if resume:
        state = load_checkpoint(Path(resume))
        compatible = {k: v for k, v in cfg.items() if k not in ("steps", "output", "device")}
        previous = {k: v for k, v in state["config"].items() if k not in ("steps", "output", "device")}
        if compatible != previous or state["dataset_files"] != manifest["files"]:
            raise ValueError("checkpoint configuration or training dataset differs")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        step = state["step"]
        if cfg["steps"] < step:
            raise ValueError("steps is less than checkpoint step")
    output = Path(cfg["output"])
    output.mkdir(parents=True, exist_ok=True)
    history = []
    start = time.monotonic()
    model.train()
    while step < cfg["steps"]:
        batches = []
        for micro in range(cfg["accumulation"]):
            offset = (step * cfg["accumulation"] + micro) * cfg["batch_size"]
            selected = [rows[(offset + i) % len(rows)] for i in range(cfg["batch_size"])]
            batches.append(collate(selected, cfg["max_length"], device))
        metrics = accumulated_step(model, batches, optimizer, cfg["max_grad_norm"])
        step += 1
        metrics["step"] = step
        history.append(metrics)
        state = {"format_version": 1, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "step": step, "config": cfg, "dataset_files": manifest["files"]}
        save_checkpoint(output / "checkpoint.pt", state)
    result = {"format_version": 1, "step": step, "history": history, "elapsed_seconds": time.monotonic() - start,
              "model": "randomly initialized byte-level TinyLM", "dataset_sha256": manifest["files"]["train.jsonl"]}
    atomic_write(output / "train_report.json", json.dumps(result, indent=2) + "\n")
    return result


def evaluate(checkpoint, dataset, split="validation"):
    state = load_checkpoint(Path(checkpoint))
    cfg = settings(state["config"])
    dataset = Path(dataset)
    manifest = verify(dataset)
    if manifest["files"] != state["dataset_files"]:
        raise ValueError("checkpoint and evaluation dataset versions differ")
    if split not in ("validation", "test"):
        raise ValueError("evaluation split must be validation or test")
    rows = read_rows(dataset, split)
    if not rows:
        raise ValueError(f"{split} split is empty")
    model = TinyLM(cfg["width"], cfg["heads"], cfg["layers"], cfg["max_length"], cfg["lora_rank"])
    model.load_state_dict(state["model"])
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for row in rows:
            batch = collate([row], cfg["max_length"], "cpu")
            loss, tokens = causal_loss_sum(model(batch["input_ids"], batch["attention_mask"]).logits, batch["labels"])
            total += loss.item()
            count += tokens.item()
    return {"split": split, "examples": len(rows), "tokens": count, "mean_nll": total / count,
            "perplexity": math.exp(total / count), "checkpoint_step": state["step"], "dataset_sha256": manifest["files"][split + ".jsonl"]}
