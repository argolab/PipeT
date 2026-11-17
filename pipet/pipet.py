"""PipeT language model.

The model keeps one stream of hidden states per position. For a model with L
layers that reads out at layer m (1 <= m <= L), every step:
1. Starts a new stream at layer 0 from a learned initial state.
2. Moves every unfinished stream up one layer. Each stream uses the weights of
   the layer it is moving through, and attends to every stream that exists, at
   the layer each has reached, and to the saved keys and values of finished
   streams.
3. Predicts token j from stream j as it reaches layer m, then adds the
   embedding of the observed token j to stream j + 1, which is at layer m - 1.
4. Saves the final key and value of the stream that has reached layer L; that
   stream is finished.

Stream 0 receives no token, so its prediction is not used: the logits at input
position i come from stream i + 1 and predict labels[i], the token after
input_ids[i]. One LayerNorm (row L of the attention LayerNorm) normalizes both
the readout and the states that give the final keys and values.

Positions use rotations. The first L-1 steps run directly while the set of
unfinished streams fills. After that every step has L of them, and on CUDA
groups of chunk_size steps run compiled.
"""

from __future__ import annotations

from typing import Optional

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


def geglu(x: torch.Tensor) -> torch.Tensor:
    a, b = x.chunk(2, dim=-1)
    return a * F.gelu(b)


def _norm(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float) -> torch.Tensor:
    """LayerNorm over the last dimension, then the given weight and bias (one row per stream, or one for all)."""
    return F.layer_norm(x, (x.size(-1),), None, None, eps) * weight + bias


def _advance(band, old_k, old_v, new_k, new_v, band_freqs, banks, n_heads: int, eps: float) -> torch.Tensor:
    """Move each stream of band [B, W, D] (oldest first) up one layer.

    banks hold one row per stream: the weights of the layer it moves through.
    Finished streams' keys and values come in two parts, old_k/old_v from before
    the current group of steps and new_k/new_v from within it. Keeping old_k as
    one tensor for the whole group, rather than appending to it at every step,
    keeps the memory saved for the backward pass linear in the sequence length.
    """
    qkv_w, out_w, ffn_in_w, ffn_out_w, ln_attn_w, ln_attn_b, ln_ffn_w, ln_ffn_b = banks
    qkv = torch.einsum("bmi,moi->bmo", _norm(band, ln_attn_w, ln_attn_b, eps), qkv_w)
    q, k, v = (split_heads(x, n_heads) for x in qkv.chunk(3, dim=-1))
    q = rotate(q, band_freqs) * q.size(-1) ** -0.5
    keys = torch.cat([new_k, rotate(k, band_freqs)], dim=1)
    values = torch.cat([new_v, v], dim=1)
    scores = torch.cat(
        [torch.einsum("bqhd,bkhd->bhqk", q, old_k), torch.einsum("bqhd,bkhd->bhqk", q, keys)], dim=-1
    )
    probs = torch.softmax(scores, dim=-1)
    n_old = old_k.size(1)
    attn = torch.einsum("bhqk,bkhd->bqhd", probs[..., :n_old], old_v) + torch.einsum(
        "bhqk,bkhd->bqhd", probs[..., n_old:], values
    )
    band = band + torch.einsum("bmi,moi->bmo", merge_heads(attn), out_w)
    ffn_in = torch.einsum("bmi,moi->bmo", _norm(band, ln_ffn_w, ln_ffn_b, eps), ffn_in_w)
    return band + torch.einsum("bmi,moi->bmo", geglu(ffn_in), ffn_out_w)


def _final_kv(h, fin_ln_w, fin_ln_b, fin_kv_w, freqs, n_heads: int, eps: float):
    """Key and value of a stream h [B, 1, D] that has reached layer L, the key rotated by freqs [1, Dh/2, 2, 2]."""
    k, v = F.linear(_norm(h, fin_ln_w, fin_ln_b, eps), fin_kv_w).chunk(2, dim=-1)
    return rotate(split_heads(k, n_heads), freqs), split_heads(v, n_heads)


def _add_at(band: torch.Tensor, i: int, x: torch.Tensor) -> torch.Tensor:
    """band with x [B, D] added to stream i, without changing band in place."""
    return torch.cat([band[:, :i], band[:, i : i + 1] + x[:, None], band[:, i + 1 :]], dim=1)


def _steady_chunk(band, old_k, old_v, slot_in, fed, freqs, banks, fin, n_heads: int, eps: float, readout_pos: int):
    """Run C steps with L unfinished streams each, compiled together.

    band [B, L-1, D] holds the streams carried in. For each step i: slot_in[:, i]
    is the initial state of the new stream, fed[:, i] the token embedding added
    after the readout to the stream one position later, and freqs[i]
    [L, Dh/2, 2, 2] the rotations of the L streams. The stream read out sits at
    position readout_pos = L - m. fin holds row L's LayerNorm weight and bias and
    key/value weights. Returns the C normalized readouts [B, C, D], the band
    carried out, and all saved keys and values.
    """
    L = band.size(1) + 1
    new_k, new_v = old_k[:, :0], old_v[:, :0]
    readouts = []
    for i in range(slot_in.size(1)):
        band = torch.cat([band, slot_in[:, i : i + 1]], dim=1)
        band = _advance(band, old_k, old_v, new_k, new_v, freqs[i], banks, n_heads, eps)
        readouts.append(_norm(band[:, readout_pos], fin[0], fin[1], eps))
        k, v = _final_kv(band[:, :1], *fin, freqs[i, :1], n_heads, eps)
        new_k, new_v = torch.cat([new_k, k], dim=1), torch.cat([new_v, v], dim=1)
        if readout_pos + 1 < L:  # at m = 1 the token goes into the next step's new stream instead
            band = _add_at(band, readout_pos + 1, fed[:, i])
        band = band[:, 1:]
    return torch.stack(readouts, dim=1), band, torch.cat([old_k, new_k], dim=1), torch.cat([old_v, new_v], dim=1)


class PipeT(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        assert config.dim % config.n_heads == 0
        L, D, H = config.n_layers, config.dim, config.n_heads
        if not 1 <= config.readout_layer <= L:
            raise ValueError(f"model.readout_layer must be between 1 and n_layers={L}, got {config.readout_layer}")
        self.n_layers, self.readout_layer, self.dim, self.n_heads = L, config.readout_layer, D, H
        self.head_dim = D // H
        d_ff = config.ffn_dim or 4 * D
        self.norm_eps = config.norm_eps
        self.rope_theta = config.rope_theta
        self.chunk_size = max(1, config.chunk_size)
        self.checkpoint_chunks = config.checkpoint_chunks
        self.compile_steps = config.compile_steps
        self.compile_mode = config.compile_mode
        self._compiled_chunk = None

        # Parameter names follow the paper's code, so its checkpoints load directly.
        self.tok_emb = nn.Embedding(config.vocab_size, D)
        self.generator = nn.Linear(D, config.vocab_size, bias=False)
        # Rows 0 through L-1 hold layer weights. Row L of the attention LayerNorm and of
        # the query/key/value weights serves finished streams and the readout; the query
        # part of row L is unused but kept, so parameter counts match the paper.
        self.ln_attn_weight = nn.Parameter(torch.ones(L + 1, D))
        self.ln_attn_bias = nn.Parameter(torch.zeros(L + 1, D))
        self.ln_ffn_weight = nn.Parameter(torch.ones(L, D))
        self.ln_ffn_bias = nn.Parameter(torch.zeros(L, D))
        self.qkv_weight = nn.Parameter(torch.empty(L + 1, 3 * D, D))
        self.attn_out_weight = nn.Parameter(torch.empty(L, D, D))
        self.ffn_in_weight = nn.Parameter(torch.empty(L, 2 * d_ff, D))
        self.ffn_out_weight = nn.Parameter(torch.empty(L, D, d_ff))
        self.slot_seed = nn.Parameter(torch.empty(D))  # initial state of every new stream
        self.register_buffer(
            "freqs_cis", precompute_freqs_cis(self.head_dim, config.max_seqlen, config.rope_theta), persistent=False
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.tok_emb.weight)
        nn.init.normal_(self.slot_seed)
        nn.init.uniform_(self.generator.weight, -self.dim**-0.5, self.dim**-0.5)
        nn.init.ones_(self.ln_attn_weight)
        nn.init.zeros_(self.ln_attn_bias)
        nn.init.ones_(self.ln_ffn_weight)
        nn.init.zeros_(self.ln_ffn_bias)
        for bank in (self.qkv_weight, self.attn_out_weight, self.ffn_in_weight, self.ffn_out_weight):
            for row in bank.unbind(0):  # initialize each layer matrix separately
                nn.init.xavier_uniform_(row)

    def rope(self, seq_len: int) -> torch.Tensor:
        if seq_len > self.freqs_cis.size(0):
            self.freqs_cis = precompute_freqs_cis(self.head_dim, seq_len, self.rope_theta).to(self.freqs_cis.device)
        return self.freqs_cis

    def _banks(self) -> tuple:
        """Layer weights with the top layer first, the order of a full set of streams (oldest first).

        A set of W < L streams, which holds layers W-1 down to 0, uses the last W rows.
        """
        params = (
            self.qkv_weight, self.attn_out_weight, self.ffn_in_weight, self.ffn_out_weight,
            self.ln_attn_weight, self.ln_attn_bias, self.ln_ffn_weight, self.ln_ffn_bias,
        )
        return tuple(p[: self.n_layers].flip(0) for p in params)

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

    def _run_streams(self, tokens: torch.Tensor) -> torch.Tensor:
        """Normalized readouts [B, T, D] of streams 1..T, given the token embeddings [B, T, D]."""
        bsz, seq_len, dim = tokens.shape
        L, m, H, eps = self.n_layers, self.readout_layer, self.n_heads, self.norm_eps
        n_steps = seq_len + m  # stream T, the last one read out, reaches layer m at step T + m
        freqs = self.rope(n_steps)
        banks = self._banks()
        fin = (self.ln_attn_weight[L], self.ln_attn_bias[L], self.qkv_weight[L, dim:])
        kv_dtype = tokens.dtype
        if torch.is_autocast_enabled(tokens.device.type):
            kv_dtype = torch.get_autocast_dtype(tokens.device.type)  # keep saved keys and values in the projection dtype
        empty = tokens.new_zeros((bsz, 0, H, self.head_dim), dtype=kv_dtype)

        # Initial states of the streams started at steps 1..n_steps, and the token added
        # after each stream's readout (nothing after the last one).
        slot_in = self.slot_seed.expand(bsz, n_steps, dim)
        if m == 1:  # the token enters the next stream at layer 0, as that stream starts
            slot_in = slot_in + F.pad(tokens, (0, 0, 1, 0))
        fed = F.pad(tokens, (0, 0, 0, 1))

        band, keys, values, readouts = tokens.new_zeros((bsz, 0, dim)), empty, empty, []
        for k in range(1, min(L, n_steps + 1)):  # fewer than L streams exist; none finishes
            band = torch.cat([band, slot_in[:, k - 1 : k]], dim=1)
            band = _advance(band, empty, empty, empty, empty, freqs[:k], tuple(b[L - k :] for b in banks), H, eps)
            if k >= m:
                readouts.append(_norm(band[:, k - m : k - m + 1], fin[0], fin[1], eps))
                if m > 1:
                    band = _add_at(band, k - m + 1, fed[:, k - m])

        use_ckpt = self.checkpoint_chunks and self.training and torch.is_grad_enabled()
        for k0 in range(L, n_steps + 1, self.chunk_size):
            k1 = min(k0 + self.chunk_size, n_steps + 1)
            freqs_chunk = torch.stack([freqs[k - L : k] for k in range(k0, k1)], dim=0)
            if keys.size(1) > 1 and not torch.compiler.is_compiling():
                # Reuse the graph as the number of saved keys and values grows.
                torch._dynamo.maybe_mark_dynamic(keys, 1)
                torch._dynamo.maybe_mark_dynamic(values, 1)
            args = (band, keys, values, slot_in[:, k0 - 1 : k1 - 1], fed[:, k0 - m : k1 - m], freqs_chunk, banks, fin,
                    H, eps, L - m)
            fn = self._chunk_fn(tokens.device)
            if use_ckpt:
                out, band, keys, values = torch.utils.checkpoint.checkpoint(fn, *args, use_reentrant=False)
            else:
                out, band, keys, values = fn(*args)
            readouts.append(out)
        return torch.cat(readouts, dim=1)[:, 1:]  # drop stream 0, which saw no token

    def forward(self, input_ids: torch.Tensor, labels: Optional[torch.Tensor] = None) -> dict:
        logits = self.generator(self._run_streams(self.tok_emb(input_ids)))
        out = {"logits": logits}
        if labels is not None:
            out["loss"] = F.cross_entropy(logits.flatten(0, 1).float(), labels.flatten(), ignore_index=-100)
        return out
