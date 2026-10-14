#!/usr/bin/env python3
"""Shared steps for synthetic dataset generation.

1. Read settings and seed the random generator.
2. Generate examples and divide them into train, validation, and test sets.
3. Check labels and input uniqueness.
4. Write the data, tokenizer, settings, and summary.

Each row stores input_ids and same-length labels; -100 means ignored.
Readable input, output, and text fields are also included. Dataset folders
contain train.jsonl, validation.jsonl, test.jsonl, tokenizer.json,
generation_config.json, summary.json, and vocab.txt.
"""

from __future__ import annotations

import json
import math
import os
import random
import string
from abc import ABC, abstractmethod
from typing import Callable, Dict, FrozenSet, Iterable, List, Sequence, Tuple

SPLIT_NAMES = ("train", "validation", "test")


# --------------------------------------------------------------------------- #
# Character tokens for separate key and value sets
# --------------------------------------------------------------------------- #
def build_extended_char_pool(exclude: FrozenSet[str] = frozenset()) -> Tuple[str, ...]:
    """Return distinct character tokens, excluding reserved characters.

    Order: ASCII, Latin-1, Greek, then Cyrillic. Split the pool in half to
    select separate key and value token sets.
    """
    seen: set = set(exclude)
    pool: List[str] = []

    def add(chars):
        for c in chars:
            if c not in seen:
                seen.add(c)
                pool.append(c)

    # ASCII
    add(string.ascii_uppercase)
    add(string.ascii_lowercase)
    add(string.digits)
    add("!#$%&()*+,-./:;<=>@[]^_`{|}~")

    # Latin-1 Supplement letters (0xC0-0xFF, skip × U+00D7 and ÷ U+00F7)
    add(chr(cp) for cp in range(0xC0, 0x100) if cp not in (0xD7, 0xF7))

    # Greek uppercase Α-Ω (0x391-0x3A9; skip unused slot 0x3A2)
    add(chr(cp) for cp in range(0x391, 0x3AA) if cp != 0x3A2)
    # Greek lowercase α-ω (0x3B1-0x3C9)
    add(chr(cp) for cp in range(0x3B1, 0x3CA))

    # Cyrillic А-я (0x410-0x44F)
    add(chr(cp) for cp in range(0x410, 0x450))

    return tuple(pool)


# --------------------------------------------------------------------------- #
# Ratio-based splitting
# --------------------------------------------------------------------------- #
def parse_ratio_splits(spec: str, allow_zero: bool = False) -> Tuple[float, float, float]:
    """Parse a split spec like "80/10/10" or "0.8/0.1/0.1" into three floats.

    With `allow_zero`, a split may be 0 (e.g. "0/1/1" for an eval-only set).
    """
    parts = spec.strip().split("/")
    if len(parts) != 3:
        raise ValueError("--splits must look like 80/10/10 or 0.8/0.1/0.1")
    try:
        values = tuple(float(part) for part in parts)
    except ValueError as exc:
        raise ValueError("--splits must contain numeric values.") from exc
    if allow_zero:
        if any(value < 0.0 for value in values) or sum(values) <= 0.0:
            raise ValueError("--splits must be non-negative with a positive total.")
    elif any(value <= 0.0 for value in values):
        raise ValueError("--splits must be strictly positive.")
    return values


def compute_split_sizes(total: int, ratios: Sequence[float]) -> Dict[str, int]:
    """Round split sizes down, then assign leftover rows by fractional part."""
    ratio_sum = sum(ratios)
    normalized = [ratio / ratio_sum for ratio in ratios]
    raw_sizes = [total * ratio for ratio in normalized]
    sizes = [math.floor(value) for value in raw_sizes]
    remainder = total - sum(sizes)

    ranked_indices = sorted(
        range(len(raw_sizes)),
        key=lambda idx: (raw_sizes[idx] - sizes[idx], -idx),
        reverse=True,
    )
    for idx in ranked_indices[:remainder]:
        sizes[idx] += 1

    return {
        split_name: int(split_size)
        for split_name, split_size in zip(SPLIT_NAMES, sizes)
    }



# --------------------------------------------------------------------------- #
# File writers
# --------------------------------------------------------------------------- #
def write_jsonl_rows(rows: Sequence[Dict[str, object]], path: str) -> None:
    """Write a sequence of row dicts as one JSON object per line."""
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")



def write_vocab_file(text: str, path: str) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text + "\n")


def write_json(obj: object, path: str) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=2)


_UNK_TOKEN = "[UNK]"


def write_tokenizer_json(vocab: List[str], special_tokens: List[str], path: str) -> None:
    """Write an HF-compatible tokenizer.json (WordLevel model, character-level split).

    vocab:          ordered list of all task tokens (regular + structural specials).
    special_tokens: subset of vocab that are structural/special for this task.
    [UNK] is appended automatically and marked special.
    """
    all_tokens = list(vocab)
    if _UNK_TOKEN not in all_tokens:
        all_tokens.append(_UNK_TOKEN)
    token_to_id: Dict[str, int] = {tok: idx for idx, tok in enumerate(all_tokens)}

    special_set = set(special_tokens) | {_UNK_TOKEN}
    added_tokens = sorted(
        [
            {
                "id": token_to_id[tok],
                "content": tok,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            }
            for tok in special_set
        ],
        key=lambda x: x["id"],
    )

    write_json(
        {
            "version": "1.0",
            "truncation": None,
            "padding": None,
            "added_tokens": added_tokens,
            "normalizer": None,
            "pre_tokenizer": {
                "type": "Split",
                "pattern": {"Regex": "[\\s\\S]"},
                "behavior": "Isolated",
                "invert": False,
            },
            "post_processor": None,
            "decoder": None,
            "model": {
                "type": "WordLevel",
                "vocab": token_to_id,
                "unk_token": _UNK_TOKEN,
            },
        },
        path,
    )


# --------------------------------------------------------------------------- #
# Check that inputs are not shared between sets
# --------------------------------------------------------------------------- #
def _default_inputs_of(rows: Sequence[Dict[str, object]]) -> Iterable[str]:
    return (str(row["input"]) for row in rows)


def verify_no_cross_split_overlap(
    all_rows: Dict[str, object],
    inputs_of: Callable[[object], Iterable[str]] = _default_inputs_of,
) -> None:
    """Raise if any visible input appears in more than one split."""
    owner_by_input: Dict[str, str] = {}
    for split_name, rows in all_rows.items():
        for input_text in inputs_of(rows):
            existing_owner = owner_by_input.get(input_text)
            if existing_owner is not None:
                raise AssertionError(
                    f"Duplicate input detected across splits: "
                    f"{existing_owner} and {split_name}."
                )
            owner_by_input[input_text] = split_name


# --------------------------------------------------------------------------- #
# Base generator
# --------------------------------------------------------------------------- #
class GeneratorCore(ABC):
    """Generate, check, save, and report a dataset through run().

    Task classes provide the individual steps. Their settings must include
    seed and output_dir.
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self.rng = self.make_rng()

    def make_rng(self):
        """Create the seeded random generator used for all examples."""
        return random.Random(self.cfg.seed)

    def run(self) -> str:
        out_path = self.prepare_output_dir()
        payload = self.build_splits()
        self.verify_splits(payload)
        self.write_outputs(payload, out_path)
        self.report(payload, out_path)
        return out_path

    def dataset_dirname(self):
        """Name of the dataset subfolder under `output_dir`, or None to use it directly."""
        return None

    def prepare_output_dir(self) -> str:
        sub = self.dataset_dirname()
        out_path = self.cfg.output_dir if not sub else os.path.join(self.cfg.output_dir, sub)
        os.makedirs(out_path, exist_ok=True)
        return out_path

    @abstractmethod
    def build_splits(self):
        """Generate and return the train, validation, and test data."""

    def verify_splits(self, payload) -> None:
        """Check generated data; the default does nothing."""

    @abstractmethod
    def write_outputs(self, payload, out_path: str) -> None:
        """Save the data and generation_config.json under out_path."""

    @abstractmethod
    def report(self, payload, out_path: str) -> None:
        """Print a summary of the saved data."""


class JsonlGeneratorCore(GeneratorCore):
    """Write generated rows as JSONL datasets.

    1. prepare() builds the vocabulary; generate_rows() returns shuffled rows.
    2. partition() divides rows by --splits; verify_split() checks each set.
    3. summary_config() and summarize_split() supply saved settings and counts.
    4. vocab_files() supplies token files; report_messages() supplies log lines.

    enforce_cross_split_unique checks for shared inputs between sets.
    show_summary_json prints the saved summary.
    """

    enforce_cross_split_unique: bool = False
    show_summary_json: bool = False

    def build_splits(self) -> Dict[str, List[Dict[str, object]]]:
        self.prepare()
        rows = self.generate_rows()
        self.split_sizes = compute_split_sizes(len(rows), self.cfg.split_ratios)
        return self.partition(rows)

    def partition(
        self, rows: Sequence[Dict[str, object]]
    ) -> Dict[str, List[Dict[str, object]]]:
        all_rows: Dict[str, List[Dict[str, object]]] = {}
        start = 0
        for split_name in SPLIT_NAMES:
            end = start + self.split_sizes[split_name]
            all_rows[split_name] = list(rows[start:end])
            start = end
        return all_rows

    def verify_splits(self, all_rows: Dict[str, List[Dict[str, object]]]) -> None:
        for split_name, rows in all_rows.items():
            self.verify_split(split_name, rows)
        if self.enforce_cross_split_unique:
            verify_no_cross_split_overlap(all_rows)

    def write_outputs(
        self, all_rows: Dict[str, List[Dict[str, object]]], out_path: str
    ) -> None:
        for split_name, rows in all_rows.items():
            write_jsonl_rows(rows, os.path.join(out_path, f"{split_name}.jsonl"))
        for filename, content in self.vocab_files(all_rows).items():
            write_vocab_file(content, os.path.join(out_path, filename))
        tok_vocab, tok_special = self.tokenizer_vocab(all_rows)
        if tok_vocab:
            write_tokenizer_json(tok_vocab, tok_special, os.path.join(out_path, "tokenizer.json"))

        self._summary = {
            "config": self.summary_config(all_rows, out_path),
            "splits": {
                split_name: self.summarize_split(rows)
                for split_name, rows in all_rows.items()
            },
        }
        write_json(self._summary, os.path.join(out_path, "summary.json"))
        write_json(self._summary["config"], os.path.join(out_path, "generation_config.json"))

    def report(self, all_rows, out_path: str) -> None:
        if self.show_summary_json:
            print(json.dumps(self._summary, indent=2))
        print(f"\nSaved JSONL dataset to: {out_path}")
        for message in self.report_messages(all_rows, out_path):
            print(message)

    # ---- subclass hooks ---------------------------------------------------- #
    def prepare(self) -> None:
        """Build token sets and check their size. Default: nothing to do."""

    def generate_rows(self) -> List[Dict[str, object]]:
        raise NotImplementedError(
            "Generators using the default build_splits must implement generate_rows()."
        )

    def verify_split(self, split_name: str, rows: Sequence[Dict[str, object]]) -> None:
        """Per-split validation. Default: nothing to check."""

    def vocab_files(self, all_rows) -> Dict[str, str]:
        """Return {filename: content} for token files, or an empty dict."""
        return {}

    def tokenizer_vocab(self, all_rows) -> Tuple[List[str], List[str]]:
        """Return (vocab, special_tokens) for this task's character tokenizer.

        vocab:          ordered list of all task tokens.
        special_tokens: subset that are structural/special (e.g. separator, query).
        Return ([], []) to skip writing tokenizer.json.
        """
        return [], []

    @abstractmethod
    def summary_config(self, all_rows, out_path: str) -> Dict[str, object]:
        ...

    @abstractmethod
    def summarize_split(self, rows: Sequence[Dict[str, object]]) -> Dict[str, object]:
        ...

    def report_messages(self, all_rows, out_path: str) -> List[str]:
        return []
