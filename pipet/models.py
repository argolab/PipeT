from __future__ import annotations

import torch.nn as nn

from pipet.config import ModelConfig
from pipet.dense_gru import DenseGRU
from pipet.pipet import PipeT
from pipet.transformer_pp import TransformerPP

MODELS = {"pipet": PipeT, "transformer_pp": TransformerPP, "dense_gru": DenseGRU}


def build_model(config: ModelConfig) -> nn.Module:
    """Build the selected model. It returns logits and, when labels are given, loss."""
    if config.vocab_size <= 0:
        raise ValueError("model.vocab_size must be set (the trainer takes it from the tokenizer)")
    if config.name not in MODELS:
        raise ValueError(f"model.name must be one of {sorted(MODELS)}, got {config.name!r}")
    return MODELS[config.name](config)
