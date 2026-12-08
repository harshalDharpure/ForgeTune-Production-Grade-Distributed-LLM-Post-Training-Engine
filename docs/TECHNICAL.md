# Technical notes

The local TinyLM is a byte-level, randomly initialized Transformer intended for mechanics testing, not a useful pretrained instruction model. Prompt tokens are ignored in the supervised objective; completion bytes and EOS are included. Raw text supervises every next byte. The data collator pads dynamically and excludes padding labels. Optimizer steps divide summed loss gradients by the number of non-ignored shifted targets across microbatches.

Checkpoints include model parameters, optimizer state, configuration, training-data digest, and optimizer step. A SHA-256 sidecar detects corruption but is not an authenticity mechanism. Restarting from the last successful optimizer step recreates the fixed cyclic sampling order. Saving checkpoint and sidecar is not an atomic multi-file transaction; a crash between writes may require restoring an earlier copy. Evaluation checks the dataset's training partition digest and evaluates only validation or test. No privacy, leakage, safety, or held-out benchmark guarantee is implied.

Paired bootstrap takes matched per-example scalar scores and computes a seeded percentile interval for candidate minus baseline. It does not establish that examples are independent or that a metric captures quality.
