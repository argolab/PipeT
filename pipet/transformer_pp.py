"""Transformer++ comparison model.

1. Embed input tokens.
2. Apply n_layers blocks with attention and feed-forward updates.
3. Predict tokens with a separate output layer.

Blocks use RMSNorm, position rotations, and SwiGLU feed-forward layers.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from pipet.config import ModelConfig


def precompute_freqs_cis(dim: int, end: int, theta: float) -> torch.Tensor:
    """[end, dim/2, 2, 2] rotation matrices for positions 0..end-1."""
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: dim // 2].float() / dim))
    freqs = torch.outer(torch.arange(end).float(), freqs)
    cos, sin = freqs.cos(), freqs.sin()
    return torch.stack((cos, -sin, sin, cos), dim=-1).view(*freqs.size(), 2, 2)


def rotate(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    """Rotate x [B, S, H, Dh] by freqs_cis [S, Dh/2, 2, 2]."""
    x_ = x.reshape(*x.shape[:-1], -1, 1, 2)
    out = (x_ * freqs_cis.float()[None, :, None]).sum(-1).flatten(3)
    return out.type_as(x)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        out = xf * torch.rsqrt((xf * xf).mean(-1, keepdim=True) + self.eps)
        return (out * self.weight.float()).type_as(x)


class Attention(nn.Module):
    def __init__(self, dim: int, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        shape = (bsz, seq_len, self.n_heads, self.head_dim)
        q = rotate(self.wq(x).view(shape), freqs_cis)
        k = rotate(self.wk(x).view(shape), freqs_cis)
        v = self.wv(x).view(shape)
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True
        )
        return self.wo(out.transpose(1, 2).reshape(bsz, seq_len, dim))

    def init_weights(self, std: float) -> None:
        for w in (self.wq, self.wk, self.wv, self.wo):
            nn.init.trunc_normal_(w.weight, mean=0.0, std=std, a=-3 * std, b=3 * std)


class FeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))

    def init_weights(self, std: float) -> None:
        out_std = self.hidden_dim ** -0.5
        for w in (self.w1, self.w3):
            nn.init.trunc_normal_(w.weight, mean=0.0, std=std, a=-3 * std, b=3 * std)
        nn.init.trunc_normal_(self.w2.weight, mean=0.0, std=out_std, a=-3 * out_std, b=3 * out_std)


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, ffn_dim: int, norm_eps: float):
        super().__init__()
        self.attention = Attention(dim, n_heads)
        self.feed_forward = FeedForward(dim, ffn_dim)
        self.attention_norm = RMSNorm(dim, norm_eps)
        self.ffn_norm = RMSNorm(dim, norm_eps)

    def forward(self, x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
        h = x + self.attention(self.attention_norm(x), freqs_cis)
        return h + self.feed_forward(self.ffn_norm(h))

    def init_weights(self, std: float) -> None:
        self.attention.init_weights(std)
        self.feed_forward.init_weights(std)


class TransformerPP(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        assert config.dim % config.n_heads == 0
        self.dim = config.dim
        self.head_dim = config.dim // config.n_heads
        self.rope_theta = config.rope_theta
        ffn_dim = config.ffn_dim or 4 * config.dim
        self.tok_emb = nn.Embedding(config.vocab_size, config.dim)
        self.layers = nn.ModuleList(
            [TransformerBlock(config.dim, config.n_heads, ffn_dim, config.norm_eps) for _ in range(config.n_layers)]
        )
        self.generator = nn.Linear(config.dim, config.vocab_size, bias=False)
        self.register_buffer(
            "freqs_cis", precompute_freqs_cis(self.head_dim, config.max_seqlen, config.rope_theta), persistent=False
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        std = self.dim ** -0.5
        nn.init.trunc_normal_(self.tok_emb.weight, mean=0.0, std=std, a=-3 * std, b=3 * std)
        for layer in self.layers:
            layer.init_weights(std)

    def rope(self, seq_len: int) -> torch.Tensor:
        """Rotations for positions 0..seq_len-1, extending the table past the training length."""
        if seq_len > self.freqs_cis.size(0):
            self.freqs_cis = precompute_freqs_cis(self.head_dim, seq_len, self.rope_theta).to(self.freqs_cis.device)
        return self.freqs_cis[:seq_len]

    def forward(self, input_ids: torch.Tensor, labels: Optional[torch.Tensor] = None) -> dict:
        h = self.tok_emb(input_ids)
        freqs_cis = self.rope(input_ids.size(1))
        for layer in self.layers:
            h = layer(h, freqs_cis)
        logits = self.generator(h)
        out = {"logits": logits}
        if labels is not None:
            out["loss"] = F.cross_entropy(logits.flatten(0, 1).float(), labels.flatten(), ignore_index=-100)
        return out
