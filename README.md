# ForgeTune

**An LLM post-training research prototype: from data curation to GPU adapter training and checkpoint recovery.**

![Status: research prototype](https://img.shields.io/badge/status-research%20prototype-7c3aed)
![Python: 3.11?3.13 declared](https://img.shields.io/badge/python-3.11%E2%80%933.13%20declared-3776ab?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.6.0-ee4c2c?logo=pytorch&logoColor=white)
![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-2ea44f)

[Quick start](#five-minute-cpu-demonstration) ? [Architecture](#architecture-and-repository-map) ? [Verification](#verified-results-and-limitations) ? [Roadmap](#roadmap-to-completion) ? [Interview guide](#interview-explanation)

### Project at a glance

| Engineering problem | What this prototype demonstrates |
|---|---|
| Build a traceable dataset | JSONL validation, group-aware splitting, optional near-duplicate screening and SHA-256 manifests |
| Train with limited GPU memory | One-step LoRA, DoRA and QLoRA smoke tests using pretrained Qwen 0.5B on an RTX 3050 6 GB GPU |
| Make updates and recovery inspectable | Token-normalized gradient accumulation, checkpoint validation and a fixed-budget resume comparison |
| Evaluate honestly | Held-out loss for the demo and paired bootstrap tooling, with limitations and unverified work documented |

**Evidence:** 17 CPU tests passed; a two-step GPU LoRA resume produced adapter tensors identical to the uninterrupted run. The GPU tests used four demo records and are integration checks, not evidence of model quality. [See test coverage and caveats](#verified-results-and-limitations).

> **Project status:** This repository is a working research prototype, not the completed production-grade distributed platform suggested by its name. It supports single-device educational experiments and has undergone small CPU and GPU smoke tests. Distributed training, comprehensive benchmark evaluation and several other original requirements remain unfinished. Do not describe planned features as implemented results.

## Contents

- [Project overview](#project-overview)
- [What works and what remains](#what-works-and-what-remains)
- [Architecture and repository map](#architecture-and-repository-map)
- [Installation](#installation)
- [Five-minute CPU demonstration](#five-minute-cpu-demonstration)
- [GPU and pretrained Qwen smoke tests](#gpu-and-pretrained-qwen-smoke-tests)
- [Data, contamination and synthetic generation](#data-contamination-and-synthetic-generation)
- [How a training update works](#how-a-training-update-works)
- [Configuration and outputs](#configuration-and-outputs)
- [Training mathematics](#training-mathematics)
- [Verified results and limitations](#verified-results-and-limitations)
- [Roadmap to completion](#roadmap-to-completion)
- [Interview explanation](#interview-explanation)
- [Interview questions and answers](#interview-questions-and-answers)
- [References](#references)

## Project overview

Post-training adapts an existing language model to follow instructions or specialize in a domain. ForgeTune explores the engineering around that process: validating examples, preventing known data leakage, preparing train/validation/test splits, masking prompt tokens, fine-tuning a model, saving checkpoints, and measuring held-out loss. It has two training paths:

1. **TinyLM:** a small, randomly initialized byte-level Transformer and native PyTorch optimizer step. It is for understanding and testing mechanics, not producing a useful language model.
2. **Transformers/PEFT:** a single-device integration using Hugging Face Trainer and PEFT. It supports configured full fine-tuning, LoRA, DoRA and 4-bit QLoRA. The full method has a CPU test using a randomly initialized fixture; the adapter methods have one-step GPU smoke tests on a pretrained Qwen model. Broader production validation is still required.

Nothing runs automatically on installation. Every training configuration specifies its step budget. The included four-record dataset is for mechanics tests only.

## What works and what remains

| Area | Implemented and verified | Remaining or not yet verified |
|---|---|---|
| Data | JSONL text and prompt/completion input; required source and license; exact deduplication; deterministic group splitting; optional MinHash candidate screening; SHA-256 manifests | Parquet, Hugging Face datasets, multi-turn formats, language identification, comprehensive PII/secret detection, semantic deduplication, scalable curation and complete reports |
| Leakage checks | Exact duplicate groups are connected; optional word-shingle overlap screening | MinHash can miss matches; no guarantee against paraphrases, undeclared relationships or benchmark contamination |
| Mathematics | Causal loss and masking primitives, sequence log probabilities, softmax, schedule, LoRA, single-process token-normalized accumulation | Additional numerical edge cases, distributed normalization and broader comparisons |
| Training | TinyLM CPU training and resume; Transformers full/LoRA CPU fixture; Qwen LoRA/DoRA/QLoRA GPU smoke tests | Useful training runs, full-parameter Qwen GPU SFT, larger models, packing, early stopping, best-model selection and production hardening |
| Evaluation | TinyLM validation/test perplexity; Transformers validation loss; paired bootstrap helper | Public benchmark integration, private held-out benchmark, coding, safety, robustness and general-knowledge evaluation |
| Synthetic data | Local teacher generation and unreviewed JSONL export | Independent verification, trusted coding execution, rejection sampling and review decisions |
| Distributed | The Transformers trainer explicitly rejects `WORLD_SIZE > 1` | DDP, FSDP, DeepSpeed, distributed checkpoints, metric aggregation and multi-GPU testing |
| Release | Basic Dockerfile and GitHub Actions workflow | Verified container and CI, fully locked transitive dependencies, clean-environment reproducibility and production monitoring |

## Architecture and repository map

```mermaid
flowchart LR
    A[JSONL examples] --> B[Validate, filter and track provenance]
    B --> C[Exact and optional near-duplicate screening]
    C --> D[Group split and SHA-256 manifest]
    D --> E[TinyLM native trainer]
    D --> F[Transformers + PEFT trainer]
    E --> G[Checkpoint and validation/test loss]
    F --> H[Adapter checkpoint and validation loss]
    D --> K[Benchmark overlap screening]
    I[Local teacher model] --> J[Unreviewed synthetic candidates]
    J -. Human review and verification required .-> A
    classDef data fill:#e0f2fe,stroke:#0369a1,color:#0c4a6e
    classDef train fill:#ede9fe,stroke:#6d28d9,color:#3b0764
    classDef result fill:#dcfce7,stroke:#15803d,color:#14532d
    classDef review fill:#fef3c7,stroke:#b45309,color:#78350f
    class A,B,C,D,K data
    class E,F,I train
    class G,H result
    class J review
```

```text
src/forgetune/data/          Data validation, splitting, MinHash and contamination
src/forgetune/losses/        Causal loss and numerical primitives
src/forgetune/adapters/      Educational LoRA linear layer
src/forgetune/trainers/      Native TinyLM and Transformers/PEFT paths
src/forgetune/evaluation/    Paired bootstrap helper
src/forgetune/synthetic/     Local teacher generation
src/forgetune/cli.py         Command-line entry point
configs/                     Explicit, bounded experiment configurations
examples/                    Original demo data and synthetic seed topics
tests/                       Automated tests
STATUS.md                    Verified and missing functionality
docs/                        Technical notes, GPU notes and completion checklist
```

## Installation

The following commands use Windows PowerShell. Python 3.13 was used in the local tests; the project declares Python 3.11–3.13. A fresh installation and all transitive dependency combinations have **not** been verified. Use a virtual environment and review package compatibility for your platform. Do not install unrelated libraries into an existing environment.

```powershell
git clone https://github.com/harshalDharpure/ForgeTune-Production-Grade-Distributed-LLM-Post-Training-Engine.git
cd ForgeTune-Production-Grade-Distributed-LLM-Post-Training-Engine
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

For an NVIDIA GPU, install a compatible CUDA-enabled PyTorch build before the project dependencies. The tested local setup used the following PyTorch build; choose the build appropriate to your driver and operating system using the [official PyTorch instructions](https://pytorch.org/get-started/previous-versions/).

```powershell
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -e ".[train,test,quantization]"
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

For CPU-only experiments, omit the CUDA-specific install and use `python -m pip install -e ".[train,test]"`. The optional `quantization` extra installs bitsandbytes; QLoRA needs a compatible GPU and CUDA build. On Linux/macOS use the virtual environment's appropriate activation script. Package files, model weights and local artifacts are excluded from Git.

Run the tests with:

```powershell
python -m unittest discover -s tests -v
```

## Five-minute CPU demonstration

This demonstration performs two small training steps on the randomly initialized TinyLM. It does not download pretrained weights.

```powershell
forgetune data prepare --input examples/demo.jsonl --output artifacts/demo --seed 1
forgetune data report --dataset artifacts/demo
forgetune train --config configs/tiny.json
forgetune evaluate --checkpoint artifacts/tiny/checkpoint.pt --dataset artifacts/demo --output artifacts/tiny/eval.json
```

If the entry point is not available, use `python -m forgetune.cli` in place of `forgetune`. The seed in the example gives the four-record demo nonempty partitions; hash-based splits can otherwise be empty, especially for small datasets.

To resume TinyLM, copy `configs/tiny.json`, increase its `steps`, and run `forgetune train --config <your-config.json> --resume artifacts/tiny/checkpoint.pt`. The TinyLM trainer checks the data hashes and other configuration. For the **Transformers** trainer, keep the original configuration including `max_steps`: changing the total step budget changes the learning-rate schedule and is rejected on resume.

## GPU and pretrained Qwen smoke tests

The supplied GPU configurations use `Qwen/Qwen2.5-0.5B`, revision `060db6499f32faf8b98477b0a26969ef7d8b9987`, licensed Apache-2.0 according to its [model card](https://huggingface.co/Qwen/Qwen2.5-0.5B). The model download is approximately 1 GB. Confirm that you have sufficient disk space and comply with the model license.

Download only when you intend to run the tests:

```powershell
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-0.5B', revision='060db6499f32faf8b98477b0a26969ef7d8b9987', allow_patterns=['*.json','*.safetensors','*.txt'], local_dir='artifacts/models/qwen2.5-0.5b')"
forgetune data prepare --input examples/demo.jsonl --output artifacts/demo --seed 1
forgetune train --config configs/qwen_gpu_smoke.json
forgetune train --config configs/qwen_dora_smoke.json
forgetune train --config configs/qwen_qlora_smoke.json
```

Each is a **one-step** smoke test. The configs require CUDA and use distinct output folders. The QLoRA config needs bitsandbytes. These commands use the GPU; stop an active command with `Ctrl+C` and check whether the most recent checkpoint was fully written. Never assume a configuration fits a particular GPU without testing it.

For fixed-budget checkpoint recovery, run `configs/qwen_gpu_resume.json` and resume its first checkpoint with the same config:

```powershell
forgetune train --config configs/qwen_gpu_resume.json
forgetune train --config configs/qwen_gpu_resume.json --resume artifacts/qwen-gpu-resume/checkpoint-1
```

An interrupted training run can resume from a successfully saved checkpoint. A run that has already completed can be resumed from an earlier checkpoint for validation; its output files may be replaced. Trainer checkpoints are not authenticated artifacts. Never load checkpoints from an untrusted source.

## Data, contamination and synthetic generation

An input line must include either `text`, or both `prompt` and `completion`, plus nonempty `source` and `license`. Optional `group_id` connects related examples and optional `domain` is included in reports. Metadata is user supplied; the pipeline does not verify licenses. Exact duplicate content connects groups before splitting.

```json
{"prompt":"Why mask padding?","completion":"Padding is not a prediction target.","group_id":"padding-1","source":"original","license":"CC0-1.0","domain":"training"}
```

Use `--near-threshold 0.8` with `data prepare` to enable optional MinHash candidate screening followed by exact word-shingle Jaccard confirmation. It is limited to 5,000 examples and may miss similar records. To screen a benchmark against a training split:

```powershell
forgetune data contamination --train artifacts/demo/train.jsonl --benchmark artifacts/demo/test.jsonl --threshold 0.8 --output artifacts/contamination.json
```

The overlap report contains row indices and similarity scores, not a proof of no leakage. Regex filtering catches only some email addresses and secret patterns; review data and licenses separately. Manifest hashes detect changes but are not signatures, and publishing all dataset files is not a single atomic transaction.

Synthetic generation uses a local model and an explicit budget:

```powershell
forgetune generate --config configs/synthetic_example.json
```

It writes candidate questions and answers with `review_status: unreviewed` and `verified_correct: false`. It does not prove correctness, run code safely, or approve examples for training. Review and independently verify outputs before use.

## How a training update works

The native single-process path accumulates summed losses across microbatches, then divides gradients by the total number of supervised shifted tokens before clipping and updating. This diagram describes the implemented TinyLM path; distributed normalization remains planned.

```mermaid
sequenceDiagram
    participant D as Prepared data
    participant T as TinyLM trainer
    participant M as Model
    participant O as Optimizer
    D->>T: Microbatches with response labels
    loop Each microbatch
        T->>M: Forward pass with causal attention
        M-->>T: Token logits
        T->>M: Backpropagate summed valid-token loss
    end
    T->>T: Divide gradients by total supervised tokens
    T->>O: Clip gradients and take one step
    O-->>T: Updated parameters
    T->>T: Save checkpoint and integrity hash
```

## Configuration and outputs

| Configuration | Purpose |
|---|---|
| `configs/tiny.json` | Two-step CPU TinyLM mechanics test |
| `configs/qwen_gpu_smoke.json` | One-step Qwen LoRA GPU test |
| `configs/qwen_dora_smoke.json` | One-step Qwen DoRA GPU test |
| `configs/qwen_qlora_smoke.json` | One-step Qwen QLoRA GPU test |
| `configs/qwen_gpu_resume.json` | Two-step Qwen LoRA checkpoint-resume test |
| `configs/synthetic_example.json` | Bounded local teacher-generation example |

Data preparation writes `train.jsonl`, `validation.jsonl`, `test.jsonl` and `manifest.json`. TinyLM writes `checkpoint.pt`, a SHA-256 sidecar and `train_report.json`. Transformers writes `run_manifest.json`, step checkpoints, `evaluation.json` and a final model or adapter. Local model-file and dataset hashes are included in the Transformers run manifest. Output under `artifacts/` is local and ignored by Git; it is not included in this repository.

## Training mathematics

For logits `z` over vocabulary items, stable log-softmax is `z_i - logsumexp(z)`. The causal objective predicts token `t+1` from tokens through `t`: logits `[B,T,V]` are compared with labels `[B,T]` after shifting. Labels equal to `-100` are ignored. Prompt tokens and padding are ignored in instruction examples; the response and EOS are supervised. A fully masked shifted batch raises an error.

For an accumulation window, the native trainer backpropagates **summed** negative log-likelihood for each microbatch and divides the accumulated gradients by the total number of valid shifted targets before clipping and stepping. This is important when microbatches have different response lengths. The educational native implementation is single-process. A distributed implementation must correctly aggregate token counts across ranks and account for DDP's gradient averaging; it is not implemented here.

LoRA freezes a base weight `W` and learns a low-rank update `W + (alpha/r) BA`, with `A` shaped `[r,in]` and `B` shaped `[out,r]`. Initializing `B` to zero makes the initial update zero. The educational adapter supports merge and unmerge; PEFT provides the LoRA/DoRA variants in the Transformers path. QLoRA trains adapters while storing the base model in 4-bit quantized form. DoRA separates weight magnitude and direction; support is supplied through PEFT and tested here only with a short smoke run.

Perplexity is `exp(total negative log-likelihood / valid token count)`. It describes prediction uncertainty on a dataset; it does not establish instruction-following quality or safety. The paired bootstrap helper resamples paired per-example score differences and reports a seeded percentile interval; its validity depends on the evaluation design and metric.

## Verified results and limitations

On 2026-12-09, **17 CPU tests passed** on Python 3.13 with CPU PyTorch 2.6.0, Transformers 4.49.0 and PEFT 0.14.0. They cover the data pipeline, heuristic overlap checks, mathematics, adapter updates, TinyLM checkpoint integrity and resume, a local random GPT-2 full/LoRA fixture, PEFT checkpoint recovery and the distributed-launch guard.

The machine had an **NVIDIA GeForce RTX 3050 6 GB Laptop GPU**. With CUDA PyTorch 2.6.0+cu126, Transformers 4.49.0, PEFT 0.14.0 and bitsandbytes 0.45.3, Qwen 0.5B completed one-step LoRA, DoRA and QLoRA smoke runs. Peak allocated PyTorch GPU memory was approximately **2.12 GB, 2.13 GB and 0.81 GB**, respectively, for those specific runs. A two-step LoRA checkpoint-resume comparison produced identical adapter tensors. These figures are observations, not general memory guarantees, model-quality results or throughput benchmarks. No claim is made for full Qwen GPU SFT or larger models.

Transformers emitted a warning that sliding-window attention was not implemented for the selected SDPA path; QLoRA also emitted a gradient-checkpointing `use_reentrant` warning. Investigate both before relying on results. The demo has four records, so validation loss is not a reliable estimate of generalization. Dataset and checkpoint hashes detect corruption but do not authenticate malicious replacements. GPU hardware availability, package support and memory usage vary.

## Roadmap to completion

1. Validate full SFT and longer adapter runs on appropriately licensed pretrained models, with controlled budgets and genuinely held-out data.
2. Implement correct multi-rank token normalization, rank-aware logging, DDP/FSDP/DeepSpeed configurations and distributed checkpoint recovery; validate on actual multi-GPU hardware.
3. Add Parquet and dataset integrations, conversational schemas, scalable approximate and semantic deduplication, stronger PII detection and contamination testing.
4. Add trusted synthetic-answer verification, human-review workflows and safe isolated coding evaluation.
5. Integrate established benchmarks, a separately held-out benchmark, error analysis, retention and safety evaluations, and experiment tracking.
6. Run the requested comparisons with documented compute budgets, supervised-token counts and actual measurements; label unrun configurations as untested.
7. Complete diagnostics, security controls, locked compatible dependencies, clean installation, CI and container validation, technical reports and release documentation.

The one-GPU laptop can support small development experiments; it cannot establish the multi-GPU acceptance criteria. See [STATUS.md](STATUS.md) and [docs/COMPLETION.md](docs/COMPLETION.md) for detailed status.

## Interview explanation

**One-minute answer:** “ForgeTune is a post-training research prototype. I built a data pipeline with provenance metadata, exact and optional approximate duplicate checks, group-aware train/validation/test splits and hash manifests. It has a native PyTorch path for studying causal loss, response masking, LoRA and token-normalized gradient accumulation, plus a Transformers/PEFT path. I validated one-step LoRA, DoRA and QLoRA on a pretrained Qwen 0.5B model using an RTX 3050, and verified that a fixed-budget LoRA checkpoint resumed to the same adapter weights. The dataset was a four-example smoke fixture, so those tests don't establish model quality. Distributed training, comprehensive evaluation and production hardening are still on the roadmap.”

**Honest resume bullets:**

- Built a Python/PyTorch prototype for reproducible JSONL curation, group-aware splitting, dataset manifests and causal-language-model training mechanics.
- Implemented and tested response masking, token-normalized gradient accumulation, educational LoRA and checkpoint integrity/resumption.
- Executed bounded Qwen 0.5B LoRA, DoRA and QLoRA GPU smoke tests; verified identical adapter tensors after fixed-budget checkpoint resumption.

Do not claim benchmark improvements, large-model support, distributed training, production deployment, or a trained domain-specialist model: those outcomes have not been demonstrated.

## Interview questions and answers

### Project and architecture

1. **What problem does ForgeTune address?** It demonstrates the data, mathematics and system mechanics involved in adapting a language model after pretraining.
2. **Is ForgeTune production-ready?** No. It is a prototype; distributed execution, evaluation breadth, operational hardening and several data features remain incomplete.
3. **Why are there two trainers?** TinyLM exposes PyTorch mechanics in a small model; the Transformers path uses established model and adapter libraries for pretrained-model experiments.
4. **What is the difference between pretraining and SFT?** Pretraining learns broad next-token prediction from large corpora; SFT adapts a model using curated instruction-response examples.
5. **What did you actually run?** CPU unit tests and small-model fixture tests, plus one-step Qwen LoRA, DoRA and QLoRA GPU smoke tests and a two-step LoRA resume comparison.
6. **What is the biggest limitation of those runs?** Four demo examples and very few steps cannot establish useful fine-tuning or model quality.
7. **Why is a fixed training budget important?** It bounds compute and makes comparisons and learning-rate schedules interpretable.
8. **Why are distributed launches rejected?** Current training, logging and artifact writes have not been made safe across ranks, so an explicit failure prevents unsupported behavior.
9. **What does the GPU memory number mean?** It is peak memory allocated by PyTorch during a specific run, not total device use or a guarantee for another configuration.
10. **What would you build next?** Reliable single-device training and held-out evaluation, followed by distributed correctness, data quality, monitoring and repeatable experiments.

### Data and reproducibility

11. **Why split data into train, validation and test?** Train fits parameters, validation supports development decisions, and test provides a final held-out assessment.
12. **Why use group-aware splitting?** Related examples assigned to different partitions can inflate evaluation; grouping keeps known relationships together.
13. **How are exact duplicates handled?** Canonicalized content is hashed; duplicates are removed, and groups linked by duplicates are joined before splitting.
14. **What is MinHash?** A compact set-similarity estimator used to screen candidate near-duplicates before exact Jaccard confirmation.
15. **Does MinHash guarantee no leakage?** No. Screening can miss similar records, particularly paraphrases, and this implementation is bounded to 5,000 records.
16. **What is Jaccard similarity?** The size of the intersection of two sets divided by the size of their union; here the sets are word shingles.
17. **What is benchmark contamination?** Training data overlaps with evaluation questions or answers, making results less representative of unseen performance.
18. **What does the contamination command do?** It identifies cross-file word-shingle matches above a threshold; it is a heuristic, not a comprehensive semantic check.
19. **What is in a dataset manifest?** Split file hashes, source hash, seed, counts, rejection reasons and available source, license and domain metadata.
20. **Why record source and license?** They support provenance and later rights review; the code cannot verify that a supplied license is accurate.
21. **Are the PII and secret filters sufficient?** No. The regex catches only certain patterns and must not be treated as comprehensive protection.
22. **What makes a split reproducible?** A fixed seed, stable group assignment, input data and pipeline version; changing relationships or data changes the result.
23. **Why can a validation split be empty?** Hash-based allocation is probabilistic; very small datasets may have no groups in a partition.
24. **What do SHA-256 hashes prove?** They detect data changes relative to a trusted recorded digest; they do not authenticate a manifest that an attacker can also alter.
25. **Why are generated teacher answers unreviewed?** A model can produce plausible but incorrect or unsafe answers; correctness requires independent verification.

### Training mathematics

26. **What is causal label shifting?** The logit at position `t` predicts the label at `t+1`, so logits and labels are offset by one position.
27. **Why mask prompt tokens?** In response-only SFT, the loss should train the desired answer rather than require the model to reproduce the prompt.
28. **Why mask padding?** Padding is an artificial batching artifact and should not contribute to the learning objective.
29. **Why include EOS?** An EOS target can teach the model when to stop; its handling must be consistent with the tokenizer and prompt format.
30. **What happens with no supervised shifted targets?** The native loss raises an error rather than returning an undefined mean or silently training on an empty batch.
31. **Why use log-sum-exp?** It stabilizes softmax and log-softmax when logits are large by avoiding direct exponentiation of large values.
32. **What is gradient accumulation?** It sums gradients across multiple microbatches before an optimizer step, allowing a larger effective batch without holding all examples at once.
33. **Why normalize by supervised tokens?** Averaging microbatch means equally gives different weight to tokens when responses have different lengths; the native trainer divides by the total valid targets.
34. **How would that change under DDP?** Sum valid-token counts across ranks and account for DDP averaging when scaling gradients. ForgeTune has not implemented or validated this.
35. **What is gradient clipping?** It bounds the gradient norm before an update to reduce the impact of unusually large gradients; it does not fix the underlying cause.
36. **What does AdamW do?** It uses adaptive first/second-moment estimates and decoupled weight decay to update trainable parameters.
37. **Why use a learning-rate schedule?** Warmup and decay can control update size during training, though their effect depends on the task and configuration.
38. **Why preserve `max_steps` on Transformers resume?** The scheduler depends on the planned total steps; changing it after saving can lead to a different schedule or a zero learning rate.
39. **What is perplexity?** Exponentiated average token negative log-likelihood. Lower perplexity does not by itself prove better instruction following.
40. **What does a paired bootstrap interval measure?** Uncertainty in an estimated average difference between paired example scores under the resampling assumptions.

### Adapters, evaluation and systems

41. **How does LoRA reduce trainable parameters?** It freezes the base weight and trains low-rank matrices whose product represents the update.
42. **Why initialize LoRA's B matrix to zero?** It makes the initial adapter update zero, so the adapted layer initially matches the base layer.
43. **What is adapter merging?** Adding the learned low-rank update to the base weight for inference; unmerging reverses it within numerical precision.
44. **What is QLoRA?** A method that trains low-rank adapters while keeping the base model quantized, reducing base-weight memory requirements.
45. **What is DoRA?** A PEFT approach that decomposes weight adaptation into magnitude and directional components; this project uses PEFT's implementation.
46. **Are DoRA and QLoRA fully supported here?** They passed one-step tests on one Qwen model and GPU. Longer runs, other devices and configurations need validation.
47. **Why use a pretrained model for the GPU smoke test?** It checks integration with real model weights and tokenizer files; a randomly initialized fixture alone cannot do that.
48. **What is in a checkpoint?** TinyLM stores model state, optimizer state, configuration, dataset hashes and step; Transformers Trainer manages its own checkpoints.
49. **What did the GPU resume comparison show?** For the tested fixed two-step budget, the resumed and uninterrupted LoRA adapter tensors matched exactly. It does not guarantee determinism everywhere.
50. **What does the SDPA warning mean?** The selected implementation warned about unsupported sliding-window attention; its effect must be investigated before research use.
51. **What is the difference between DDP and FSDP?** DDP replicates the model and synchronizes gradients; FSDP shards model state across workers. Neither is implemented in the current trainer.
52. **What is DeepSpeed ZeRO?** A family of optimizer, gradient and parameter sharding strategies intended to reduce per-device memory; it is planned, not validated here.
53. **Why are public benchmarks not enough?** Benchmarks can be contaminated or incomplete; robust evaluation needs held-out examples, task coverage, error analysis and careful interpretation.
54. **How would you test catastrophic forgetting?** Compare base and adapted models on a separately held-out general-domain suite under the same evaluation settings.
55. **What does the Dockerfile prove?** Only that a container recipe exists. It has not been built and validated as part of the reported tests.
56. **What would make an experiment auditable?** Record model/tokenizer revisions, data hashes, config, seed, code/dependency versions, hardware, budgets, checkpoints and actual evaluation outputs.
57. **Why not claim a production deployment?** There is no validated distributed runtime, complete monitoring, tested recovery across workers or production service deployment.
58. **What is the role of `trust_remote_code=False`?** It avoids automatically executing model repository code when loading a model; it does not make every downloaded artifact inherently trustworthy.
59. **Why is a model revision recorded?** A pinned revision helps identify the exact upstream model and tokenizer; local file hashes provide an additional integrity record.
60. **How should this project be presented?** Describe the implemented prototype and measured smoke tests, then explain limitations and the concrete roadmap without inventing results.

## References

- Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762).
- Hu et al., [LoRA](https://arxiv.org/abs/2106.09685).
- Dettmers et al., [QLoRA](https://arxiv.org/abs/2305.14314).
- Liu et al., [DoRA](https://arxiv.org/abs/2402.09353).
- Zhou et al., [LIMA](https://arxiv.org/abs/2305.11206).
- Wang et al., [Self-Instruct](https://arxiv.org/abs/2212.10560).
- Lambert et al., [Tülu 3](https://arxiv.org/abs/2411.15124).
- Rajbhandari et al., [ZeRO](https://arxiv.org/abs/1910.02054).
- Dao et al., [FlashAttention](https://arxiv.org/abs/2205.14135).
- [Transformers gradient accumulation documentation](https://huggingface.co/docs/transformers/grad_accumulation).

## License

ForgeTune project code is available under the [Apache License 2.0](LICENSE). The original demonstration examples are dedicated under CC0-1.0 as stated in [DATA_CARD.md](DATA_CARD.md). Downloaded models, dependencies and other third-party materials remain subject to their own licenses; review them before use or redistribution.
