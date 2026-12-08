"""Single-process token-normalized optimizer step for educational use."""
import torch
from forgetune.losses.core import causal_loss_sum


def accumulated_step(model, batches, optimizer, max_grad_norm: float):
    """Accumulate summed causal NLL, normalize by all shifted targets, then step.

    Each batch has input_ids, attention_mask, and labels [B,T]. This is single
    process only; DDP requires global token counts and DDP averaging correction.
    """
    if max_grad_norm <= 0:
        raise ValueError("max_grad_norm must be positive")
    optimizer.zero_grad(set_to_none=True)
    total_tokens = 0
    total_nll = 0.0
    try:
        for batch in batches:
            output = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
            loss, count = causal_loss_sum(output.logits, batch["labels"])
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite loss")
            loss.backward()
            total_nll += loss.item()
            total_tokens += count.item()
        if not total_tokens:
            raise ValueError("no supervised targets")
        for parameter in model.parameters():
            if parameter.grad is not None:
                parameter.grad.div_(total_tokens)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm, error_if_nonfinite=True)
        optimizer.step()
        return {"loss": total_nll / total_tokens, "tokens": total_tokens, "gradient_norm": norm.item()}
    except BaseException:
        optimizer.zero_grad(set_to_none=True)
        raise
