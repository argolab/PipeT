"""Read and train tokenizer JSON files.

Text uses a learned byte-pair tokenizer. Synthetic datasets use one token
per character, with the tokenizer written by the data generator.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

from tokenizers import Tokenizer as HFTokenizer

BOS, EOS = "<bos>", "<eos>"


class BPETokenizer:
    def __init__(self, path: str):
        assert os.path.isfile(path), path
        self.hf_tok = HFTokenizer.from_file(path)
        self.n_words: int = self.hf_tok.get_vocab_size()
        vocab = self.hf_tok.get_vocab()
        self.bos_id: Optional[int] = vocab.get(BOS)
        self.eos_id: Optional[int] = vocab.get(EOS)

    def encode(self, s: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        tokens = self.hf_tok.encode(s).ids
        if add_bos:
            tokens = [self.bos_id] + tokens
        if add_eos:
            tokens = tokens + [self.eos_id]
        return tokens

    def decode(self, tokens: Sequence[int]) -> str:
        return self.hf_tok.decode(list(tokens))


def build_tokenizer(path: Optional[str]) -> BPETokenizer:
    if not path:
        raise ValueError("data.tokenizer.path must point to a tokenizer JSON file")
    return BPETokenizer(path)


def iter_parquet_texts(files: Iterable[Path]):
    import pyarrow.parquet as pq

    for f in files:
        for batch in pq.ParquetFile(f).iter_batches(columns=["text"]):
            yield from (t or "" for t in batch.column("text").to_pylist())


def train_bpe_tokenizer(texts: Iterable[str], vocab_size: int, save_path: str) -> None:
    """Train and save a byte-pair tokenizer with <bos>=0 and <eos>=1."""
    from tokenizers.decoders import ByteLevel as ByteLevelDecoder
    from tokenizers.models import BPE
    from tokenizers.pre_tokenizers import ByteLevel
    from tokenizers.trainers import BpeTrainer

    tok = HFTokenizer(BPE())
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tok.decoder = ByteLevelDecoder()
    trainer = BpeTrainer(vocab_size=vocab_size, special_tokens=[BOS, EOS], initial_alphabet=ByteLevel.alphabet())
    tok.train_from_iterator(texts, trainer=trainer)
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    tok.save(save_path)
