"""DenseGRU comparison model.

1. Embed input tokens.
2. Apply n_layers GRU layers, each with normalization and a residual addition.
3. Normalize and predict tokens using the embedding weights.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from pipet.config import ModelConfig


class _DenseGRULayer(nn.Module):
    def __init__(self, dim: int, norm_eps: float):
        super().__init__()
        self.norm = nn.LayerNorm(dim, eps=norm_eps)
        self.gru = nn.GRU(dim, dim, num_layers=1, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.gru(self.norm(x))
        return x + h


class DenseGRU(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.tok_emb = nn.Embedding(config.vocab_size, config.dim)
        self.layers = nn.ModuleList([_DenseGRULayer(config.dim, config.norm_eps) for _ in range(config.n_layers)])
        self.final_norm = nn.LayerNorm(config.dim, eps=config.norm_eps)
        nn.init.normal_(self.tok_emb.weight, std=config.dim ** -0.5)

    def forward(self, input_ids: torch.Tensor, labels: Optional[torch.Tensor] = None) -> dict:
        x = self.tok_emb(input_ids)
        for layer in self.layers:
            x = layer(x)
        logits = F.linear(self.final_norm(x), self.tok_emb.weight)
        out = {"logits": logits}
        if labels is not None:
            out["loss"] = F.cross_entropy(logits.flatten(0, 1).float(), labels.flatten(), ignore_index=-100)
        return out
