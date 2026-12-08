"""Causal language-model mathematics. Requires PyTorch."""
import math
import torch
import torch.nn.functional as F


def log_softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    return x - torch.logsumexp(x, dim=dim, keepdim=True)


def softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    return log_softmax(x, dim).exp()


def causal_loss_sum(logits: torch.Tensor, labels: torch.Tensor):
    """Return summed NLL and count for logits [B,T,V], labels [B,T]; -100 is ignored."""
    if logits.ndim != 3 or labels.shape != logits.shape[:2]:
        raise ValueError("expected logits [B,T,V] and labels [B,T]")
    shifted = labels[:, 1:].contiguous()
    count = (shifted != -100).sum()
    if count.item() == 0:
        raise ValueError("no supervised next-token targets")
    loss = F.cross_entropy(logits[:, :-1, :].contiguous().view(-1, logits.size(-1)).float(), shifted.view(-1), ignore_index=-100, reduction="sum")
    return loss, count


def causal_loss(logits, labels):
    loss, count = causal_loss_sum(logits, labels)
    return loss / count


def sequence_log_probs(logits, labels):
    if logits.ndim != 3 or labels.shape != logits.shape[:2]:
        raise ValueError("expected logits [B,T,V] and labels [B,T]")
    targets = labels[:, 1:]
    mask = targets != -100
    safe_targets = targets.masked_fill(~mask, 0)
    values = F.log_softmax(logits[:, :-1, :].float(), -1).gather(-1, safe_targets.unsqueeze(-1)).squeeze(-1)
    return values.masked_fill(~mask, 0).sum(-1), mask.sum(-1)


def perplexity(total_nll: float, tokens: int) -> float:
    if tokens <= 0 or not math.isfinite(total_nll):
        raise ValueError("finite NLL and positive token count required")
    return math.exp(total_nll / tokens)


def cosine_lr(step: int, total_steps: int, warmup_steps: int, peak: float) -> float:
    if not (0 <= warmup_steps < total_steps and 0 <= step <= total_steps and peak >= 0):
        raise ValueError("invalid schedule")
    if warmup_steps and step < warmup_steps:
        return peak * step / warmup_steps
    return peak * 0.5 * (1 + math.cos(math.pi * (step - warmup_steps) / (total_steps - warmup_steps)))
