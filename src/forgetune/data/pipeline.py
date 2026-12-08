"""Deterministic, conservative JSONL dataset preparation."""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections import Counter
from pathlib import Path

SECRET = re.compile(r"(?i)(?:\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b|\b(?:sk|ghp|github_pat)-[A-Za-z0-9_-]{16,}\b)")


def digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", text=True)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def normalize(row: dict) -> dict:
    if not isinstance(row, dict):
        raise ValueError("example must be an object")
    if isinstance(row.get("text"), str) and row["text"].strip():
        text = row["text"].strip()
        result = {"text": text}
    elif all(isinstance(row.get(k), str) and row[k].strip() for k in ("prompt", "completion")):
        result = {"prompt": row["prompt"].strip(), "completion": row["completion"].strip()}
        text = result["prompt"] + "\n" + result["completion"]
    else:
        raise ValueError("expected nonempty text or prompt and completion")
    if SECRET.search(text):
        raise ValueError("potential email address or secret")
    for key in ("group_id", "source", "license", "domain"):
        if key in row:
            if not isinstance(row[key], str) or not row[key].strip():
                raise ValueError(f"{key} must be a nonempty string")
            result[key] = row[key].strip()
    if not result.get("source") or not result.get("license"):
        raise ValueError("source and license are required")
    return result


def canonical(row: dict) -> str:
    text = row.get("text", row.get("prompt", "") + "\n" + row.get("completion", ""))
    return " ".join(text.casefold().split())


def prepare(source: Path, destination: Path, seed: int = 42, near_threshold: float | None = None) -> dict:
    raw = source.read_bytes()
    accepted, rejected, seen = [], Counter(), {}
    parent = {}

    def find(key):
        parent.setdefault(key, key)
        if parent[key] != key:
            parent[key] = find(parent[key])
        return parent[key]

    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[max(a, b)] = min(a, b)
    for number, line in enumerate(raw.decode("utf-8-sig").splitlines(), 1):
        try:
            row = normalize(json.loads(line))
        except (ValueError, TypeError) as exc:
            rejected[str(exc)] += 1
            continue
        key = digest(canonical(row).encode())
        # Exact duplicates connect groups, even when only one copy survives.
        group = "group:" + row["group_id"] if "group_id" in row else "content:" + key
        find(group)
        if key in seen:
            union(group, seen[key])
            rejected["exact duplicate"] += 1
            continue
        seen[key] = group
        row["content_sha256"] = key
        accepted.append(row)
    if not accepted:
        raise ValueError("no valid examples")
    near_pairs = 0
    if near_threshold is not None:
        from .minhash import similar_pairs
        removed = set()
        for i, j, _ in similar_pairs([canonical(row) for row in accepted], near_threshold):
            a, b = accepted[i], accepted[j]
            group_a = "group:" + a["group_id"] if "group_id" in a else "content:" + a["content_sha256"]
            group_b = "group:" + b["group_id"] if "group_id" in b else "content:" + b["content_sha256"]
            union(group_a, group_b)
            removed.add(j)
            near_pairs += 1
        rejected["near duplicate"] += len(removed)
        accepted = [row for i, row in enumerate(accepted) if i not in removed]
    # A stable group hash ensures every explicit group remains in the same split.
    splits = {"train": [], "validation": [], "test": []}
    for row in accepted:
        group = "group:" + row["group_id"] if "group_id" in row else "content:" + row["content_sha256"]
        component = find(group)
        value = int(digest(f"{seed}:{component}".encode())[:16], 16) / 2**64
        split = "train" if value < .8 else "validation" if value < .9 else "test"
        splits[split].append(row)
    files = {}
    for split, rows in splits.items():
        text = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
        atomic_write(destination / f"{split}.jsonl", text)
        files[f"{split}.jsonl"] = digest(text.encode("utf-8"))
    manifest = {"schema_version": 1, "source_sha256": digest(raw), "seed": seed,
                "counts": {k: len(v) for k, v in splits.items()}, "rejected": dict(rejected),
                "domains": dict(Counter(r.get("domain", "unspecified") for r in accepted)),
                "sources": sorted({r["source"] for r in accepted}),
                "licenses": sorted({r["license"] for r in accepted}), "files": files,
                "near_duplicate_threshold": near_threshold, "near_duplicate_pairs": near_pairs,
                "warning": "Near-duplicate screening is optional and imperfect; semantic overlap and benchmark contamination are not comprehensively detected."}
    atomic_write(destination / "manifest.json", json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def verify(destination: Path) -> dict:
    manifest = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
    if set(manifest.get("files", {})) != {"train.jsonl", "validation.jsonl", "test.jsonl"}:
        raise ValueError("manifest must contain exactly the expected dataset partitions")
    for name, expected in manifest["files"].items():
        if digest((destination / name).read_bytes()) != expected:
            raise ValueError(f"integrity check failed: {name}")
    return manifest
