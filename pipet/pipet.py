"""PipeT language model.

For a model with L layers:
1. Add the next token at layer 0 and advance active tokens by one layer.
2. Use each active token's current layer to select its weights.
3. After layer L-1, save the token's final key and value for later attention.
4. Predict the output for position t from its state after layer 0.

Positions use rotations. The first L-1 steps run directly while the active
set fills. On CUDA, full sets run in compiled groups of chunk_size steps.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from pipet.config import ModelConfig
from pipet.transformer_pp import precompute_freqs_cis, rotate


def split_heads(x: torch.Tensor, n_heads: int) -> torch.Tensor:
    b, t, d = x.shape
    return x.view(b, t, n_heads, d // n_heads)


def merge_heads(x: torch.Tensor) -> torch.Tensor:
    b, t, h, dh = x.shape
    return x.contiguous().view(b, t, h * dh)


def swiglu(x: torch.Tensor) -> torch.Tensor:
    a, b = x.chunk(2, dim=-1)
    return F.silu(a) * b


def _steady_step(
    band_h: torch.Tensor,  # [B, L, D] active tokens, newest last
    final_k: torch.Tensor,  # [B, F, H, Dh] saved keys from completed tokens, already rotated
    final_v: torch.Tensor,
    band_freqs: torch.Tensor,  # [L, Dh/2, 2, 2] rotations for the band's absolute positions
    qkv_w: torch.Tensor,  # layer weights in reverse order, one row per active token
    attn_out_w: torch.Tensor,
    ffn_in_w: torch.Tensor,
    ffn_out_w: torch.Tensor,
    ln_attn_w: torch.Tensor,
    ln_attn_b: torch.Tensor,
    ln_ffn_w: torch.Tensor,
    ln_ffn_b: torch.Tensor,
    fin_ln_w: torch.Tensor,  # [D] row L: normalize completed tokens
    fin_ln_b: torch.Tensor,
    fin_kv_w: torch.Tensor,  # [2D, D]
    n_heads: int,
    norm_eps: float,
    d_model: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Advance L active tokens by one layer; return their states and the oldest token's final key/value."""
    h_norm = F.layer_norm(band_h, (d_model,), None, None, norm_eps)
    h_norm = h_norm * ln_attn_w.unsqueeze(0) + ln_attn_b.unsqueeze(0)
    q, k, v = torch.einsum("bmi,moi->bmo", h_norm, qkv_w).chunk(3, dim=-1)
    q = rotate(split_heads(q, n_heads), band_freqs)
    k = rotate(split_heads(k, n_heads), band_freqs)
    k_full = torch.cat([final_k, k], dim=1)
    v_full = torch.cat([final_v, split_heads(v, n_heads)], dim=1)
    scale = (d_model // n_heads) ** -0.5
    scores = torch.einsum("bqhd,bkhd->bhqk", q * scale, k_full)
    attn = torch.einsum("bhqk,bkhd->bqhd", torch.softmax(scores, dim=-1), v_full)
    band_h = band_h + torch.einsum("bmi,moi->bmo", merge_heads(attn), attn_out_w)

    f_norm = F.layer_norm(band_h, (d_model,), None, None, norm_eps)
    f_norm = f_norm * ln_ffn_w.unsqueeze(0) + ln_ffn_b.unsqueeze(0)
    ffn_in = torch.einsum("bmi,moi->bmo", f_norm, ffn_in_w)
    band_h = band_h + torch.einsum("bmi,moi->bmo", swiglu(ffn_in), ffn_out_w)

    h0 = F.layer_norm(band_h[:, :1, :], (d_model,), None, None, norm_eps)
    h0 = h0 * fin_ln_w.view(1, 1, -1) + fin_ln_b.view(1, 1, -1)
    k1, v1 = F.linear(h0, fin_kv_w).chunk(2, dim=-1)
    k1 = rotate(split_heads(k1, n_heads), band_freqs[:1])
    return band_h, k1, split_heads(v1, n_heads)


def _steady_chunk(
    band_h: torch.Tensor,  # [B, L-1, D] band carried into the chunk
    h_in: torch.Tensor,  # [B, C, D] token inputs of the chunk
    final_k: torch.Tensor,
    final_v: torch.Tensor,
    freqs_chunk: torch.Tensor,  # [C, L, Dh/2, 2, 2] per-step band rotations
    qkv_w: torch.Tensor,
    attn_out_w: torch.Tensor,
    ffn_in_w: torch.Tensor,
    ffn_out_w: torch.Tensor,
    ln_attn_w: torch.Tensor,
    ln_attn_b: torch.Tensor,
    ln_ffn_w: torch.Tensor,
    ln_ffn_b: torch.Tensor,
    fin_ln_w: torch.Tensor,
    fin_ln_b: torch.Tensor,
    fin_kv_w: torch.Tensor,
    n_heads: int,
    norm_eps: float,
    d_model: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run C steps with L active tokens per step, compiled together."""
    readouts = []
    for j in range(h_in.size(1)):
        band_h = torch.cat([band_h, h_in[:, j : j + 1, :]], dim=1)
        band_h, k1, v1 = _steady_step(
            band_h, final_k, final_v, freqs_chunk[j],
            qkv_w, attn_out_w, ffn_in_w, ffn_out_w, ln_attn_w, ln_attn_b, ln_ffn_w, ln_ffn_b,
            fin_ln_w, fin_ln_b, fin_kv_w, n_heads, norm_eps, d_model,
        )
        final_k = torch.cat([final_k, k1], dim=1)
        final_v = torch.cat([final_v, v1], dim=1)
        readouts.append(band_h[:, -1:, :])
        band_h = band_h[:, 1:, :]
    return torch.cat(readouts, dim=1), band_h, final_k, final_v


class PipeT(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        assert config.dim % config.n_heads == 0
        L, D, H = config.n_layers, config.dim, config.n_heads
        self.n_layers, self.dim, self.n_heads = L, D, H
        self.head_dim = D // H
        self.d_ff = config.ffn_dim or 4 * D
        self.norm_eps = config.norm_eps
        self.rope_theta = config.rope_theta
        self.chunk_size = max(1, config.chunk_size)
        self.checkpoint_chunks = config.checkpoint_chunks
        self.compile_steps = config.compile_steps
        self.compile_mode = config.compile_mode
        self._compiled_chunk = None

        self.tok_emb = nn.Embedding(config.vocab_size, D)
        # Rows 0 through L-1 hold layer weights. The extra row L computes
        # the key/value for a token that has completed all L layers.
        self.tilt_ln_attn_weight = nn.Parameter(torch.ones(L + 1, D))
        self.tilt_ln_attn_bias = nn.Parameter(torch.zeros(L + 1, D))
        self.tilt_ln_ffn_weight = nn.Parameter(torch.ones(L, D))
        self.tilt_ln_ffn_bias = nn.Parameter(torch.zeros(L, D))
        self.tilt_qkv_weight = nn.Parameter(torch.empty(L + 1, 3 * D, D))
        self.tilt_attn_out_weight = nn.Parameter(torch.empty(L, D, D))
        self.tilt_ffn_in_weight = nn.Parameter(torch.empty(L, 2 * self.d_ff, D))
        self.tilt_ffn_out_weight = nn.Parameter(torch.empty(L, D, self.d_ff))
        self.generator = nn.Linear(D, config.vocab_size, bias=False)
        self.register_buffer(
            "freqs_cis", precompute_freqs_cis(self.head_dim, config.max_seqlen, config.rope_theta), persistent=False
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        std = self.dim ** -0.5
        nn.init.trunc_normal_(self.tok_emb.weight, mean=0.0, std=std, a=-3 * std, b=3 * std)
        nn.init.ones_(self.tilt_ln_attn_weight)
        nn.init.zeros_(self.tilt_ln_attn_bias)
        nn.init.ones_(self.tilt_ln_ffn_weight)
        nn.init.zeros_(self.tilt_ln_ffn_bias)
        for bank in (self.tilt_qkv_weight, self.tilt_attn_out_weight, self.tilt_ffn_in_weight, self.tilt_ffn_out_weight):
            for row in bank.unbind(0):  # initialize each layer matrix separately
                nn.init.xavier_uniform_(row)

    def rope(self, seq_len: int) -> torch.Tensor:
        if seq_len > self.freqs_cis.size(0):
            self.freqs_cis = precompute_freqs_cis(self.head_dim, seq_len, self.rope_theta).to(self.freqs_cis.device)
        return self.freqs_cis

    def _banks(self) -> tuple:
        """Order weights by active position m (layer L-1-m), followed by the completed-token row L."""
        L, D = self.n_layers, self.dim
        return (
            self.tilt_qkv_weight[:L].flip(0),
            self.tilt_attn_out_weight.flip(0),
            self.tilt_ffn_in_weight.flip(0),
            self.tilt_ffn_out_weight.flip(0),
            self.tilt_ln_attn_weight[:L].flip(0),
            self.tilt_ln_attn_bias[:L].flip(0),
            self.tilt_ln_ffn_weight.flip(0),
            self.tilt_ln_ffn_bias.flip(0),
            self.tilt_ln_attn_weight[L],
            self.tilt_ln_attn_bias[L],
            self.tilt_qkv_weight[L, D:, :],
        )

    def _chunk_fn(self, device: torch.device):
        use_compile = device.type == "cuda" if self.compile_steps is None else self.compile_steps
        if not use_compile:
            return _steady_chunk
        if self._compiled_chunk is None:
            cfg = torch._dynamo.config  # allow a separate graph for the shorter last chunk
            for name in ("recompile_limit", "cache_size_limit"):
                if getattr(cfg, name, 0) and getattr(cfg, name) < 64:
                    setattr(cfg, name, 64)
            self._compiled_chunk = torch.compile(_steady_chunk, dynamic=None, mode=self.compile_mode)
        return self._compiled_chunk

    def _ramp_step(self, band_h: torch.Tensor, band_freqs: torch.Tensor, banks: tuple) -> torch.Tensor:
        """Advance active tokens before L tokens are present; none completes yet."""
        L, tb = self.n_layers, band_h.size(1)
        sl = slice(L - tb, L)
        qkv_w, attn_out_w, ffn_in_w, ffn_out_w, ln_attn_w, ln_attn_b, ln_ffn_w, ln_ffn_b = banks[:8]
        h_norm = F.layer_norm(band_h, (self.dim,), None, None, self.norm_eps)
        h_norm = h_norm * ln_attn_w[sl].unsqueeze(0) + ln_attn_b[sl].unsqueeze(0)
        q, k, v = torch.einsum("bmi,moi->bmo", h_norm, qkv_w[sl]).chunk(3, dim=-1)
        q = rotate(split_heads(q, self.n_heads), band_freqs)
        k = rotate(split_heads(k, self.n_heads), band_freqs)
        attn = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), split_heads(v, self.n_heads).transpose(1, 2), is_causal=False
        ).transpose(1, 2)
        band_h = band_h + torch.einsum("bmi,moi->bmo", merge_heads(attn), attn_out_w[sl])
        f_norm = F.layer_norm(band_h, (self.dim,), None, None, self.norm_eps)
        f_norm = f_norm * ln_ffn_w[sl].unsqueeze(0) + ln_ffn_b[sl].unsqueeze(0)
        ffn_in = torch.einsum("bmi,moi->bmo", f_norm, ffn_in_w[sl])
        return band_h + torch.einsum("bmi,moi->bmo", swiglu(ffn_in), ffn_out_w[sl])

    def _chunk(self, band_carry, final_k, final_v, h_in, t0: int, freqs, *banks):
        L, C = self.n_layers, h_in.size(1)
        if band_carry.size(1) == L - 1:  # adding the next token gives L active tokens
            freqs_chunk = torch.stack([freqs[t0 + j - L + 1 : t0 + j + 1] for j in range(C)], dim=0)
            if final_k.size(1) > 1 and not torch.compiler.is_compiling():
                # Reuse the graph as the number of saved keys and values grows.
                torch._dynamo.maybe_mark_dynamic(final_k, 1)
                torch._dynamo.maybe_mark_dynamic(final_v, 1)
            return self._chunk_fn(h_in.device)(
                band_carry, h_in, final_k, final_v, freqs_chunk, *banks, self.n_heads, self.norm_eps, self.dim
            )
        band_h, readouts = band_carry, []
        for j in range(C):
            t = t0 + j
            band_freqs = freqs[max(0, t + 1 - L) : t + 1]
            band_h = torch.cat([band_h, h_in[:, j : j + 1, :]], dim=1)
            if band_h.size(1) == L:
                band_h, k1, v1 = _steady_step(
                    band_h, final_k, final_v, band_freqs, *banks, self.n_heads, self.norm_eps, self.dim
                )
                final_k = torch.cat([final_k, k1], dim=1)
                final_v = torch.cat([final_v, v1], dim=1)
                readouts.append(band_h[:, -1:, :])
                band_h = band_h[:, 1:, :]
            else:
                band_h = self._ramp_step(band_h, band_freqs, banks)
                readouts.append(band_h[:, -1:, :])
        return torch.cat(readouts, dim=1), band_h, final_k, final_v

    def _run_wavefront(self, h: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = h.shape
        banks = self._banks()
        freqs = self.rope(seq_len)
        kv_dtype = h.dtype
        if torch.is_autocast_enabled(h.device.type):
            kv_dtype = torch.get_autocast_dtype(h.device.type)  # keep saved keys and values in the projection dtype
        band = h.new_zeros((bsz, 0, dim))
        final_k = h.new_zeros((bsz, 0, self.n_heads, self.head_dim), dtype=kv_dtype)
        final_v = h.new_zeros((bsz, 0, self.n_heads, self.head_dim), dtype=kv_dtype)
        use_ckpt = self.checkpoint_chunks and self.training and torch.is_grad_enabled()
        out = []
        for t0 in range(0, seq_len, self.chunk_size):
            args = (band, final_k, final_v, h[:, t0 : t0 + self.chunk_size, :], t0, freqs, *banks)
            if use_ckpt:
                readouts, band, final_k, final_v = torch.utils.checkpoint.checkpoint(
                    self._chunk, *args, use_reentrant=False
                )
            else:
                readouts, band, final_k, final_v = self._chunk(*args)
            out.append(readouts)
        return torch.cat(out, dim=1)

    def forward(self, input_ids: torch.Tensor, labels: Optional[torch.Tensor] = None) -> dict:
        h = self._run_wavefront(self.tok_emb(input_ids))
        logits = self.generator(h)
        out = {"logits": logits}
        if labels is not None:
            out["loss"] = F.cross_entropy(logits.flatten(0, 1).float(), labels.flatten(), ignore_index=-100)
        return out
