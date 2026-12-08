# TinyLM five-minute mechanics demo

Install the training dependencies using `python -m pip install -e ".[train,test]"`, then run:

```powershell
$env:PYTHONPATH = "src"
python -m forgetune.cli data prepare --input examples/demo.jsonl --output artifacts/demo --seed 1
python -m forgetune.cli train --config configs/tiny.json
python -m forgetune.cli evaluate --checkpoint artifacts/tiny/checkpoint.pt --dataset artifacts/demo --output artifacts/tiny/eval.json
```

To resume, increase `steps` in a copy of `configs/tiny.json`, then pass `--resume artifacts/tiny/checkpoint.pt`. To run the educational adapter path, set `lora_rank` to 2 and choose a different output directory. This model begins with random weights and the four-record dataset is only for verifying mechanics. Scores are real calculations but do not measure useful language ability. The evaluation partition is illustrative and is not a private benchmark.
## Synthetic candidate generation

`python -m forgetune.cli generate --config configs/synthetic_example.json` uses a locally downloaded teacher and writes question/answer candidates for review. The example config has an explicit token and candidate budget. The output is not automatically accepted as training data: every answer is unverified. This path does not perform trusted-reference verification, code execution, difficulty classification or human-review decisions.
