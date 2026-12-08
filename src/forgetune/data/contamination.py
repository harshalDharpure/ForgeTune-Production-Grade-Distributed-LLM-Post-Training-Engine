"""Leakage screening for prepared splits or external JSONL benchmarks."""
import json
from pathlib import Path
from forgetune.data.minhash import similar_pairs
from forgetune.data.pipeline import canonical, digest, normalize


def contamination(train_path: Path, benchmark_path: Path, threshold: float = 0.8):
    def read(path):
        rows = []
        for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if "text" not in row and not ("prompt" in row and "completion" in row):
                    raise ValueError("missing text or prompt/completion")
                rows.append(canonical(row))
            except (ValueError, TypeError) as exc:
                raise ValueError(f"invalid JSONL at line {number}: {exc}") from exc
        return rows
    train, benchmark = read(train_path), read(benchmark_path)
    combined = train + benchmark
    matches = []
    for i, j, score in similar_pairs(combined, threshold):
        if i < len(train) <= j:
            matches.append({"train_index": i, "benchmark_index": j - len(train), "jaccard": score})
    return {"train_sha256": digest(train_path.read_bytes()), "benchmark_sha256": digest(benchmark_path.read_bytes()),
            "threshold": threshold, "train_examples": len(train), "benchmark_examples": len(benchmark),
            "matches": matches, "warning": "Heuristic word-shingle screening can miss paraphrases and short examples."}
