# Completion checklist

The master prompt is larger than the currently verified implementation. Check items only when both code and supporting evidence exist.

- [x] Small CPU mathematical and optimizer tests; all-masked causal batches fail explicitly.
- [x] Exact and declared-group data split tests; optional bounded near-duplicate screening.
- [x] CPU TinyLM checkpoint save, integrity check and deterministic resume test.
- [x] CPU Transformers full and LoRA one-step smoke tests on a randomly initialized local fixture.
- [x] One-step pretrained Qwen LoRA SFT smoke test on real weights, validation evaluation and fixed-budget GPU checkpoint resume; the demo is not a held-out benchmark.
- [ ] Validate full-parameter SFT and longer LoRA, DoRA and QLoRA runs. One-step Qwen adapter smoke tests have run with recorded memory.
- [ ] Token-normalized distributed training and multi-GPU DDP, FSDP and DeepSpeed checkpoint recovery.
- [ ] Complete data formats, scalable approximate and semantic deduplication, provenance, contamination checks and reports.
- [ ] Synthetic-answer verification, safe isolated coding evaluation and human review workflow.
- [ ] Broad evaluation suites, held-out benchmark and paired error analyses.
- [ ] Diagnostics, security and production service requirements; fully pinned compatibility-tested environment.
- [ ] Required experiment matrix and hardware presets with evidence or explicit untested labels.
- [ ] Validated Docker, clean install, CI, research report, interview material and release documentation.

A successful smoke test does not measure model quality. This computer has only one GPU, so multi-GPU acceptance requires additional hardware.
