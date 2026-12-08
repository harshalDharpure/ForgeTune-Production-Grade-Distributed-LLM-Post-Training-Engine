"""Generate unverified instruction candidates and export for human review."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from forgetune.data.pipeline import atomic_write


def generate(seeds, teacher, *, candidates=2, max_new_tokens=128):
    if not isinstance(candidates, int) or not 1 <= candidates <= 8:
        raise ValueError("candidates must be between 1 and 8")
    if not isinstance(max_new_tokens, int) or not 1 <= max_new_tokens <= 512:
        raise ValueError("max_new_tokens must be between 1 and 512")
    records, seen = [], set()
    for index, seed in enumerate(seeds):
        if not isinstance(seed, str) or not seed.strip():
            raise ValueError(f"seed {index} must be nonempty text")
        question = teacher(f"Write one precise technical question about: {seed.strip()}\nQuestion:", max_new_tokens).strip()
        if not question:
            continue
        for candidate in range(candidates):
            answer = teacher(f"Answer the technical question carefully.\nQuestion: {question}\nAnswer:", max_new_tokens).strip()
            if not answer:
                continue
            normalized = " ".join((question + "\n" + answer).casefold().split())
            key = hashlib.sha256(normalized.encode()).hexdigest()
            if key in seen:
                continue
            seen.add(key)
            records.append({"group_id": f"seed-{index}", "question": question, "answer": answer,
                            "candidate": candidate, "review_status": "unreviewed", "verified_correct": False,
                            "content_sha256": key})
    return records


def generate_local(config):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    required = {"model", "revision", "seeds", "output", "seed", "max_new_tokens", "candidates"}
    if not required <= config.keys():
        raise ValueError(f"missing fields: {sorted(required - config.keys())}")
    max_new_tokens, candidates = config["max_new_tokens"], config["candidates"]
    if not isinstance(max_new_tokens, int) or not 1 <= max_new_tokens <= 512 or not isinstance(candidates, int) or not 1 <= candidates <= 8:
        raise ValueError("invalid generation budget")
    seeds = json.loads(Path(config["seeds"]).read_text(encoding="utf-8-sig"))
    if not isinstance(seeds, list) or not 1 <= len(seeds) <= 100:
        raise ValueError("seed file must contain a list of 1–100 topics")
    set_seed(config["seed"])
    tokenizer = AutoTokenizer.from_pretrained(config["model"], revision=config["revision"], trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(config["model"], revision=config["revision"], trust_remote_code=False)
    device = "cuda" if config.get("device") == "cuda" else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    model.to(device).eval()
    def teacher(prompt, limit):
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=limit, do_sample=True, temperature=.7,
                                    pad_token_id=tokenizer.eos_token_id)
        return tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    records = generate(seeds, teacher, candidates=candidates, max_new_tokens=max_new_tokens)
    output = Path(config["output"])
    atomic_write(output, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records))
    report = {"model": config["model"], "revision": config["revision"], "seed": config["seed"],
              "max_new_tokens": max_new_tokens, "candidates": candidates, "records": len(records),
              "status": "all outputs require human review; correctness is not verified"}
    atomic_write(output.with_suffix(output.suffix + ".manifest.json"), json.dumps(report, indent=2) + "\n")
    return report
