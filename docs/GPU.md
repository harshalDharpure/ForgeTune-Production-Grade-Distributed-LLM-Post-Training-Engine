# RTX 3050 smoke-test configuration

`configs/qwen_gpu_smoke.json` uses a single optimizer step, batch size 1, maximum 64 tokens and LoRA rank 4. It is a mechanics test, not a training experiment or quality benchmark. The model revision is pinned to Qwen/Qwen2.5-0.5B at `060db6499f32faf8b98477b0a26969ef7d8b9987` (Apache-2.0). Download the revision into `artifacts/models/qwen2.5-0.5b` and prepare the demo dataset with seed 1 before running. The config requires CUDA and fails instead of silently using CPU.

This machine has one 6 GB NVIDIA RTX 3050 Laptop GPU. Memory fit, CUDA and runtime depend on the installed PyTorch build and other applications. Multi-GPU runs require separate hardware and have not been tested here. The local model hashes and data hashes are recorded in the run manifest. See STATUS.md for actual test results.

## Results observed on this machine

On 2026-12-09, one-step LoRA, DoRA and QLoRA Qwen 0.5B smoke tests completed on the RTX 3050 with CUDA-enabled PyTorch 2.6.0 and bitsandbytes 0.45.3. Peak allocated PyTorch GPU memory was approximately 2.12 GB for LoRA, 2.13 GB for DoRA and 0.81 GB for QLoRA. These are allocation observations for these specific tiny runs, not memory-fit guarantees. A two-step LoRA run resumed from step one with identical adapter tensors to its uninterrupted counterpart. Transformers emitted a sliding-window attention warning, and QLoRA emitted a checkpointing warning; investigate these before research use.

Local tests used the workspace paths `.cuda`, `.bnb`, `.deps`, and `src` in `PYTHONPATH`, with `.cuda` before `.deps`, plus `PYTHONNOUSERSITE=1` and `HF_HUB_OFFLINE=1`. These are local development dependencies, not a portable environment lock. The original `max_steps` and other configuration must remain unchanged on resume.
