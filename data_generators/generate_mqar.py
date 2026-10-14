#!/usr/bin/env python3
"""Generate key/value recall data (MQAR).

Based on Algorithm 1 of Arora et al., "Zoology: Measuring and Improving
Recall in Efficient Language Models" (arXiv:2312.04927).

1. Put D distinct key/value pairs in the first 2D input positions.
2. Repeat each key once later in the input; sample positions with --power_a.
3. Set labels at those query positions to the matching values.
4. Set all other labels to -100 (ignored).

Answers are not added to the input. Rows store input_ids and labels for the
trainer; input, output, and text are readable copies (text equals input).
Use scripts/make_synthetic_datasets.sh for the paper settings, or run:
    python data_generators/generate_mqar.py --help

Each dataset includes train.jsonl, validation.jsonl, test.jsonl, tokenizer.json,
generation_config.json, summary.json, and vocab.txt.
"""

from __future__ import annotations

import argparse
import math
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from generator_core import (
    JsonlGeneratorCore,
    build_extended_char_pool,
    parse_ratio_splits,
)


FILLER_TOKEN = "."
_CHAR_POOL = build_extended_char_pool(exclude=frozenset({FILLER_TOKEN}))
MAX_VOCAB = len(_CHAR_POOL) // 2
IGNORE_INDEX = -100


@dataclass(frozen=True)
class GenConfig:
    seq_len: int
    vocab_size: int
    num_kv_pairs: int
    dataset_size: int
    power_a: float
    split_ratios: Tuple[float, float, float]
    split_spec: str
    seed: int
    output_dir: str


def parse_args() -> GenConfig:
    parser = argparse.ArgumentParser(
        description="Generate MQAR with an answer label at each query position."
    )
    parser.add_argument(
        "--seq_len",
        type=int,
        required=True,
        help="Input length in tokens (must be even).",
    )
    parser.add_argument(
        "--vocab_size",
        type=int,
        required=True,
        help="Number of possible keys, and the same number of possible values.",
    )
    parser.add_argument(
        "--num_kv_pairs",
        "--num_pairs",
        dest="num_kv_pairs",
        type=int,
        required=True,
        help="Number of key/value pairs and later queries per example.",
    )
    parser.add_argument(
        "--dataset_size",
        "--num_examples",
        dest="dataset_size",
        type=int,
        required=True,
        help="Total examples across train/validation/test.",
    )
    parser.add_argument(
        "--power_a",
        type=float,
        default=0.1,
        help="Power-law exponent alpha used to sample distinct query slots.",
    )
    parser.add_argument("--splits", type=str, default="80/10/10")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output_dir", type=str, default="./datasets")
    args = parser.parse_args()

    if args.seq_len < 4 or args.seq_len % 2:
        raise ValueError("--seq_len must be even and >= 4.")
    if not 1 <= args.vocab_size <= MAX_VOCAB:
        raise ValueError(f"--vocab_size must be in [1, {MAX_VOCAB}].")
    if args.num_kv_pairs < 1:
        raise ValueError("--num_kv_pairs must be >= 1.")
    if args.num_kv_pairs > args.vocab_size:
        raise ValueError("--num_kv_pairs cannot exceed --vocab_size.")
    # We reserve D key/value slots and at least D two-token query/filler slots.
    if 4 * args.num_kv_pairs > args.seq_len:
        raise ValueError("Need seq_len >= 4 * num_kv_pairs.")
    if args.dataset_size < 1:
        raise ValueError("--dataset_size must be >= 1.")
    if not math.isfinite(args.power_a) or args.power_a <= 0:
        raise ValueError("--power_a must be finite and > 0.")

    return GenConfig(
        seq_len=args.seq_len,
        vocab_size=args.vocab_size,
        num_kv_pairs=args.num_kv_pairs,
        dataset_size=args.dataset_size,
        power_a=args.power_a,
        split_ratios=parse_ratio_splits(args.splits),
        split_spec=args.splits,
        seed=args.seed,
        output_dir=args.output_dir,
    )


def build_token_vocabs(vocab_size: int) -> Tuple[List[str], List[str]]:
    mid = len(_CHAR_POOL) // 2
    return list(_CHAR_POOL[:vocab_size]), list(_CHAR_POOL[mid : mid + vocab_size])


def weighted_sample_without_replacement(rng, weights: Sequence[float], count: int) -> List[int]:
    """Sample weighted choices one at a time, without choosing the same slot twice."""
    available = list(range(len(weights)))
    remaining_weights = list(weights)
    selected: List[int] = []
    for _ in range(count):
        threshold = rng.random() * sum(remaining_weights)
        cumulative = 0.0
        chosen = len(remaining_weights) - 1
        for idx, weight in enumerate(remaining_weights):
            cumulative += weight
            if threshold <= cumulative:
                chosen = idx
                break
        selected.append(available.pop(chosen))
        remaining_weights.pop(chosen)
    return selected


def build_row(
    rng,
    cfg: GenConfig,
    key_tokens: Sequence[str],
    value_tokens: Sequence[str],
    token_to_id: Dict[str, int],
) -> Dict[str, object]:
    keys = rng.sample(list(key_tokens), cfg.num_kv_pairs)
    values = rng.sample(list(value_tokens), cfg.num_kv_pairs)

    chars = [FILLER_TOKEN] * cfg.seq_len
    labels = [IGNORE_INDEX] * cfg.seq_len
    for pair_idx, (key, value) in enumerate(zip(keys, values)):
        chars[2 * pair_idx] = key
        chars[2 * pair_idx + 1] = value

    context_size = 2 * cfg.num_kv_pairs
    num_query_slots = (cfg.seq_len - context_size) // 2
    weights = [cfg.power_a * ((idx + 1) ** (cfg.power_a - 1.0)) for idx in range(num_query_slots)]
    query_slots = weighted_sample_without_replacement(
        rng, weights, cfg.num_kv_pairs
    )

    query_records = []
    for key, value, slot in zip(keys, values, query_slots):
        position = context_size + 2 * slot
        chars[position] = key
        labels[position] = token_to_id[value]
        first_position = 2 * keys.index(key)
        query_records.append((position, key, value, position - first_position))

    query_records.sort()
    input_text = "".join(chars)
    output_text = "".join(value for _, _, value, _ in query_records)
    return {
        "input": input_text,
        "output": output_text,
        "text": input_text,
        "input_ids": [token_to_id[token] for token in chars],
        "labels": labels,
        "seq_len": cfg.seq_len,
        "num_kv_pairs": cfg.num_kv_pairs,
        "query_positions": [position for position, _, _, _ in query_records],
        "interaction_distances": [distance for _, _, _, distance in query_records],
    }


def verify_rows(
    rows: Sequence[Dict[str, object]],
    split_name: str,
    cfg: GenConfig,
    key_tokens: Sequence[str],
    value_tokens: Sequence[str],
    token_to_id: Dict[str, int],
) -> None:
    expected_keys = {
        "input", "output", "text", "input_ids", "labels", "seq_len",
        "num_kv_pairs", "query_positions", "interaction_distances",
    }
    key_set, value_set = set(key_tokens), set(value_tokens)
    seen_inputs = set()
    context_size = 2 * cfg.num_kv_pairs

    for row in rows:
        if set(row) != expected_keys:
            raise AssertionError(f"[{split_name}] unexpected row schema: {sorted(row)}")
        text = str(row["text"])
        if text != row["input"] or len(text) != cfg.seq_len:
            raise AssertionError(f"[{split_name}] text must equal the length-N input.")
        if row["seq_len"] != cfg.seq_len or row["num_kv_pairs"] != cfg.num_kv_pairs:
            raise AssertionError(f"[{split_name}] row metadata does not match config.")
        if text in seen_inputs:
            raise AssertionError(f"[{split_name}] duplicate visible input.")
        seen_inputs.add(text)

        input_ids = row["input_ids"]
        labels = row["labels"]
        positions = row["query_positions"]
        distances = row["interaction_distances"]
        if len(input_ids) != cfg.seq_len or len(labels) != cfg.seq_len:
            raise AssertionError(f"[{split_name}] input_ids/labels must have length N.")
        if len(positions) != cfg.num_kv_pairs or len(set(positions)) != len(positions):
            raise AssertionError(f"[{split_name}] expected D distinct queries.")
        if positions != sorted(positions):
            raise AssertionError(f"[{split_name}] query_positions must be sorted.")
        if len(distances) != cfg.num_kv_pairs:
            raise AssertionError(f"[{split_name}] expected D interaction distances.")
        if input_ids != [token_to_id[token] for token in text]:
            raise AssertionError(f"[{split_name}] input_ids disagree with tokenizer vocabulary.")

        mapping: Dict[str, str] = {}
        first_positions: Dict[str, int] = {}
        for idx in range(cfg.num_kv_pairs):
            key, value = text[2 * idx], text[2 * idx + 1]
            if key not in key_set or value not in value_set:
                raise AssertionError(f"[{split_name}] malformed binding prefix.")
            if key in mapping or value in mapping.values():
                raise AssertionError(f"[{split_name}] bindings must be one-to-one.")
            mapping[key] = value
            first_positions[key] = 2 * idx

        answers = []
        expected_distances = []
        position_set = set(positions)
        for pos, label in enumerate(labels):
            if pos in position_set:
                if pos < context_size or (pos - context_size) % 2:
                    raise AssertionError(f"[{split_name}] query is outside a query slot.")
                key = text[pos]
                if key not in mapping or label != token_to_id[mapping[key]]:
                    raise AssertionError(f"[{split_name}] incorrect query label.")
                answers.append(mapping[key])
                expected_distances.append(pos - first_positions[key])
            elif label != IGNORE_INDEX:
                raise AssertionError(f"[{split_name}] non-query label must be ignored.")
        if row["output"] != "".join(answers):
            raise AssertionError(f"[{split_name}] output metadata is out of query order.")
        if distances != expected_distances:
            raise AssertionError(f"[{split_name}] interaction distances are incorrect.")


class MqarPaperGenerator(JsonlGeneratorCore):
    enforce_cross_split_unique = True
    show_summary_json = True

    def dataset_dirname(self) -> str:
        cfg = self.cfg
        return (
            f"MQAR_paper_L{cfg.seq_len}_V{cfg.vocab_size}_D{cfg.num_kv_pairs}"
            f"_N{cfg.dataset_size}_a{cfg.power_a:g}_seed{cfg.seed}_jsonl"
        )

    def prepare(self) -> None:
        self.key_tokens, self.value_tokens = build_token_vocabs(self.cfg.vocab_size)
        vocab = self.key_tokens + self.value_tokens + [FILLER_TOKEN]
        self.token_to_id = {token: idx for idx, token in enumerate(vocab)}

    def generate_rows(self) -> List[Dict[str, object]]:
        rows: List[Dict[str, object]] = []
        seen = set()
        attempts = 0
        max_attempts = max(100_000, 100 * self.cfg.dataset_size)
        while len(rows) < self.cfg.dataset_size and attempts < max_attempts:
            attempts += 1
            row = build_row(
                self.rng, self.cfg, self.key_tokens, self.value_tokens, self.token_to_id
            )
            if row["input"] in seen:
                continue
            seen.add(row["input"])
            rows.append(row)
        if len(rows) != self.cfg.dataset_size:
            raise RuntimeError(
                "Could not sample enough globally unique MQAR examples; "
                "increase seq_len/vocab_size or reduce dataset_size."
            )
        self.rng.shuffle(rows)
        return rows

    def verify_split(self, split_name, rows) -> None:
        verify_rows(
            rows, split_name, self.cfg, self.key_tokens, self.value_tokens,
            self.token_to_id,
        )

    def vocab_files(self, all_rows) -> Dict[str, str]:
        return {"vocab.txt": "".join(self.token_to_id)}

    def tokenizer_vocab(self, all_rows):
        return list(self.token_to_id), []

    def summarize_split(self, rows) -> Dict[str, object]:
        distances = [d for row in rows for d in row["interaction_distances"]]
        label_count = sum(sum(label != IGNORE_INDEX for label in row["labels"]) for row in rows)
        return {
            "num_examples": len(rows),
            "num_unique_inputs": len({row["input"] for row in rows}),
            "num_supervised_tokens": label_count,
            "queries_per_example": dict(Counter(len(row["query_positions"]) for row in rows)),
            "interaction_distance": {
                "min": min(distances) if distances else None,
                "max": max(distances) if distances else None,
                "mean": sum(distances) / len(distances) if distances else None,
            },
        }

    def summary_config(self, all_rows, out_path) -> Dict[str, object]:
        cfg = self.cfg
        return {
            "task": "MQAR_paper",
            "paper": "Zoology: Measuring and Improving Recall in Efficient Language Models",
            "seq_len": cfg.seq_len,
            "seq_len_definition": "model input length N; answers are position-aligned labels",
            "vocab_size": cfg.vocab_size,
            "vocab_size_definition": "number of keys and also number of values",
            "model_vocab_size_without_unk": len(self.token_to_id),
            "num_kv_pairs": cfg.num_kv_pairs,
            "num_queries": cfg.num_kv_pairs,
            "power_a": cfg.power_a,
            "filler_token": FILLER_TOKEN,
            "dataset_size": cfg.dataset_size,
            "split_spec": cfg.split_spec,
            "splits": self.split_sizes,
            "seed": cfg.seed,
            "supervision": "labels[t] is the bound value when input_ids[t] is a query; otherwise -100",
            "text_format": "text == input; output is answer metadata only",
            "uniqueness": "visible inputs are unique within and across splits",
            "format": "plain_jsonl",
            "output_path": out_path,
        }

    def report_messages(self, all_rows, out_path) -> List[str]:
        return [
            "Verified: every example has D distinct bindings and D distributed queries.",
            "Verified: labels are position-aligned and ignored outside query positions.",
            "Verified: visible inputs are unique within and across splits.",
        ]


def main() -> None:
    MqarPaperGenerator(parse_args()).run()


if __name__ == "__main__":
    main()

