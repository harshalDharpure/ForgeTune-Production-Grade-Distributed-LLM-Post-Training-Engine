# Requirements and milestones

1. Data: validated formats, provenance, deduplication, group-aware splits, contamination checks, reports and manifests.
2. Mathematics: tested causal objectives, adapter operations, token-normalized gradients and edge cases.
3. Training: reproducible full/adapter SFT, evaluation, checkpoint/resume, diagnostics and model metadata.
4. Scaling: distributed synchronization, safe distributed checkpointing and hardware validation.
5. Release: verified dependency lock, CI, containers, benchmarks, cards, documentation and reproducibility evidence.

Current design implements a subset of milestones 1 and 2. Exact and group split only cannot guarantee near-duplicate isolation. A production trainer must divide summed losses by the total valid shifted labels across the entire accumulation window and all ranks, accounting for DDP's gradient averaging. Group assignment must use connected components when multiple relationships overlap. Packing requires a block-diagonal causal attention mask; concatenation alone is unsafe.

Core numerical definitions: softmax(x)_i = exp(x_i - logsumexp(x)); causal loss = sum(-log p(label[t+1] | tokens through t)) / number of non-ignored shifted labels. LoRA modifies a frozen weight W by (alpha/r) BA, with A [r,in] and B [out,r]; B starts at zero. An all-masked batch is an error, rather than a NaN or zero loss.

References: [LoRA](https://arxiv.org/abs/2106.09685), [QLoRA](https://arxiv.org/abs/2305.14314), [DoRA](https://arxiv.org/abs/2402.09353), [Self-Instruct](https://arxiv.org/abs/2212.10560), [ZeRO](https://arxiv.org/abs/1910.02054), [FlashAttention](https://arxiv.org/abs/2205.14135), [Attention Is All You Need](https://arxiv.org/abs/1706.03762), [LIMA](https://arxiv.org/abs/2305.11206), [Tulu 3](https://arxiv.org/abs/2411.15124).
