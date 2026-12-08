"""Command line interface."""
import argparse
import json
from pathlib import Path
from .data.pipeline import atomic_write, prepare, verify


def main():
    parser = argparse.ArgumentParser(prog="forgetune", description="Auditable LLM post-training experiments")
    commands = parser.add_subparsers(dest="command", required=True)
    data = commands.add_parser("data")
    sub = data.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--input", type=Path, required=True)
    prep.add_argument("--output", type=Path, required=True)
    prep.add_argument("--seed", type=int, default=42)
    prep.add_argument("--near-threshold", type=float, help="optional MinHash candidate screening and exact Jaccard threshold")
    check = sub.add_parser("contamination", help="screen training data against benchmark JSONL")
    check.add_argument("--train", type=Path, required=True)
    check.add_argument("--benchmark", type=Path, required=True)
    check.add_argument("--threshold", type=float, default=0.8)
    check.add_argument("--output", type=Path)
    report = sub.add_parser("report")
    report.add_argument("--dataset", type=Path, required=True)
    synth = commands.add_parser("generate", help="generate unreviewed examples using a local teacher model")
    synth.add_argument("--config", type=Path, required=True)
    train = commands.add_parser("train", help="run a bounded educational TinyLM experiment")
    train.add_argument("--config", type=Path, required=True)
    train.add_argument("--resume", type=Path)
    ev = commands.add_parser("evaluate", help="evaluate a TinyLM checkpoint")
    ev.add_argument("--checkpoint", type=Path, required=True)
    ev.add_argument("--dataset", type=Path, required=True)
    ev.add_argument("--split", choices=["validation", "test"], default="validation")
    ev.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "data":
            if args.action == "prepare":
                result = prepare(args.input, args.output, args.seed, args.near_threshold)
            elif args.action == "report":
                result = verify(args.dataset)
            else:
                from .data.contamination import contamination
                result = contamination(args.train, args.benchmark, args.threshold)
                if args.output:
                    atomic_write(args.output, json.dumps(result, indent=2) + "\n")
        elif args.command == "generate":
            from .synthetic.generate import generate_local
            result = generate_local(json.loads(args.config.read_text(encoding="utf-8-sig")))
        elif args.command == "train":
            config = json.loads(args.config.read_text(encoding="utf-8-sig"))
            backend = config.pop("backend", "tiny")
            if backend == "tiny":
                from .trainers.tiny import train as run_train
            elif backend == "transformers":
                from .trainers.hf import train_hf as run_train
            else:
                raise ValueError("backend must be tiny or transformers")
            result = run_train(config, args.resume)
        else:
            from .trainers.tiny import evaluate
            result = evaluate(args.checkpoint, args.dataset, args.split)
            if args.output:
                atomic_write(args.output, json.dumps(result, indent=2) + "\n")
    except (OSError, ValueError, ImportError) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
