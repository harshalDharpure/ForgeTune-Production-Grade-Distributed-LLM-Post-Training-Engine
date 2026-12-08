"""A minimal LoRA linear layer for studying adapter mathematics."""
import math
import torch
from torch import nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        if rank <= 0 or alpha <= 0:
            raise ValueError("rank and alpha must be positive")
        self.base = base
        self.base.requires_grad_(False)
        self.a = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device, dtype=base.weight.dtype))
        self.b = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device, dtype=base.weight.dtype))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
        self.scale = alpha / rank
        self.merged = False

    def forward(self, x):
        result = self.base(x)
        return result if self.merged else result + F.linear(F.linear(x, self.a), self.b) * self.scale

    @torch.no_grad()
    def merge(self):
        if self.merged:
            raise RuntimeError("already merged")
        self.base.weight.add_((self.b @ self.a) * self.scale)
        self.merged = True

    @torch.no_grad()
    def unmerge(self):
        if not self.merged:
            raise RuntimeError("not merged")
        self.base.weight.sub_((self.b @ self.a) * self.scale)
        self.merged = False

    def train(self, mode=True):
        if mode and self.merged:
            raise RuntimeError("unmerge before training")
        return super().train(mode)


def parameter_counts(model):
    return {"total": sum(p.numel() for p in model.parameters()), "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad)}
