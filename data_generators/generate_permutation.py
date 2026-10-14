#!/usr/bin/env python3
"""Generate permutation composition data.

Based on Li, Guo & Andreas, "(How) Do Language Models Track State?"
(arXiv:2503.02854). S3 uses three items; S5 uses five.

1. Start from the identity permutation.
2. Draw L actions uniformly, including the identity.
3. Apply each action: state_t[j] = state_{t-1}[a_t[j] - 1].
   Permutation entries start at 1; each permutation is one character token.
4. Label every position with its resulting state (--supervision dense),
   or label only the last position (--supervision final).

Labels align with input positions. The initial state is not an input or label.
Rows store input_ids and labels for training. The output field is the final
state for reference; states records every state. text equals input.
Use scripts/make_synthetic_datasets.sh for the paper settings, or run:
    python data_generators/generate_permutation.py --help

Each dataset includes train.jsonl, validation.jsonl, test.jsonl, tokenizer.json,
generation_config.json, summary.json, and vocab.txt. generation_config.json
also records the token-to-permutation mapping and even/odd parity.
"""

from __future__ import annotations

import argparse
import itertools
import math
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from generator_core import (
    JsonlGeneratorCore,
    build_extended_char_pool,
    parse_ratio_splits,
)


IGNORE_INDEX = -100
SUPERVISION_MODES = ("dense", "final")
_CHAR_POOL = build_extended_char_pool()
# n! symbols must fit in the pool: S5 needs 120, S6 would need 720.
MAX_ITEMS = max(n for n in range(1, 8) if math.factorial(n) <= len(_CHAR_POOL))

Perm = Tuple[int, ...]


# --------------------------------------------------------------------------- #
# Permutation operations
# --------------------------------------------------------------------------- #
def all_permutations(num_items: int) -> List[Perm]:
    """List permutations in sorted order; entries start at 1, and the identity is first."""
    return list(itertools.permutations(range(1, num_items + 1)))


def apply_action(state: Perm, action: Perm) -> Perm:
    """The paper's update: state_t[j] = state_{t-1}[a_t[j] - 1]."""
    return tuple(state[a - 1] for a in action)


def permutation_parity(perm: Perm) -> int:
    """0 for even, 1 for odd (inversion count mod 2)."""
    inversions = sum(
        perm[i] > perm[j] for i in range(len(perm)) for j in range(i + 1, len(perm))
    )
    return inversions % 2


def composition_table(perms: Sequence[Perm]) -> List[List[int]]:
    """table[s][a] = index of apply_action(perms[s], perms[a])."""
    index = {perm: i for i, perm in enumerate(perms)}
    return [[index[apply_action(s, a)] for a in perms] for s in perms]


def reference_states(actions: Sequence[Perm], num_items: int) -> List[Perm]:
    """state_1..state_L by direct composition, independent of the table."""
    state = tuple(range(1, num_items + 1))
    states = []
    for action in actions:
        state = apply_action(state, action)
        states.append(state)
    return states


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class GenConfig:
    num_items: int
    seq_len: int
    dataset_size: int
    supervision: str
    split_ratios: Tuple[float, float, float]
    split_spec: str
    seed: int
    output_dir: str
    vocab_size: Optional[int] = None


def parse_args(argv: Optional[Sequence[str]] = None) -> GenConfig:
    parser = argparse.ArgumentParser(
        description="Generate permutation sequences and label the resulting states."
    )
    parser.add_argument(
        "--num_items",
        type=int,
        required=True,
        help=f"Number of items (3 for S3, 5 for S5; at most {MAX_ITEMS}).",
    )
    parser.add_argument(
        "--seq_len", type=int, required=True, help="Number of actions L per example."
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
        "--supervision",
        choices=SUPERVISION_MODES,
        default="dense",
        help="dense: label the state at every position; final: last position only.",
    )
    parser.add_argument(
        "--splits",
        type=str,
        default="80/10/10",
        help="train/validation/test ratios; a split may be 0 (e.g. 0/1/1 for eval-only).",
    )
    parser.add_argument(
        "--vocab_size",
        type=int,
        default=None,
        help="Pad the tokenizer to exactly this many ids with reserved symbols that "
        "never occur in the data (e.g. 128, so S3 and S5 share one model vocab). "
        "Default: n! symbols + [UNK].",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output_dir", type=str, default="./datasets")
    args = parser.parse_args(argv)

    if not 2 <= args.num_items <= MAX_ITEMS:
        raise ValueError(f"--num_items must be in [2, {MAX_ITEMS}].")
    if args.vocab_size is not None and not (
        math.factorial(args.num_items) + 1 <= args.vocab_size <= len(_CHAR_POOL) + 1
    ):
        raise ValueError(
            f"--vocab_size must fit n! symbols + [UNK] and at most {len(_CHAR_POOL) + 1}."
        )
    if args.seq_len < 1:
        raise ValueError("--seq_len must be >= 1.")
    if args.dataset_size < 1:
        raise ValueError("--dataset_size must be >= 1.")
    # Inputs are unique across the whole dataset, so there must be enough of them.
    if math.factorial(args.num_items) ** args.seq_len < args.dataset_size:
        raise ValueError(
            f"Only {math.factorial(args.num_items)}^{args.seq_len} distinct inputs exist; "
            "reduce --dataset_size or increase --seq_len."
        )

    return GenConfig(
        num_items=args.num_items,
        seq_len=args.seq_len,
        dataset_size=args.dataset_size,
        supervision=args.supervision,
        split_ratios=parse_ratio_splits(args.splits, allow_zero=True),
        split_spec=args.splits,
        seed=args.seed,
        output_dir=args.output_dir,
        vocab_size=args.vocab_size,
    )


# --------------------------------------------------------------------------- #
# Rows
# --------------------------------------------------------------------------- #
def build_row(
    rng,
    cfg: GenConfig,
    symbols: Sequence[str],
    table: Sequence[Sequence[int]],
) -> Dict[str, object]:
    group_order = len(symbols)
    actions = rng.choices(range(group_order), k=cfg.seq_len)
    states = []
    state = 0  # identity
    for action in actions:
        state = table[state][action]
        states.append(state)

    if cfg.supervision == "dense":
        labels = list(states)
    else:
        labels = [IGNORE_INDEX] * (cfg.seq_len - 1) + [states[-1]]

    input_text = "".join(symbols[a] for a in actions)
    return {
        "input": input_text,
        "output": symbols[states[-1]],
        "text": input_text,
        "input_ids": list(actions),
        "labels": labels,
        "states": "".join(symbols[s] for s in states),
        "seq_len": cfg.seq_len,
        "num_items": cfg.num_items,
    }


def verify_rows(
    rows: Sequence[Dict[str, object]],
    split_name: str,
    cfg: GenConfig,
    perms: Sequence[Perm],
    symbols: Sequence[str],
) -> None:
    """Recompute every row from its visible input by direct composition."""
    expected_keys = {
        "input", "output", "text", "input_ids", "labels", "states", "seq_len", "num_items",
    }
    symbol_to_perm = dict(zip(symbols, perms))
    symbol_to_id = {symbol: i for i, symbol in enumerate(symbols)}
    perm_to_id = {perm: i for i, perm in enumerate(perms)}
    parity = {perm: permutation_parity(perm) for perm in perms}
    seen_inputs = set()

    for row in rows:
        if set(row) != expected_keys:
            raise AssertionError(f"[{split_name}] unexpected row schema: {sorted(row)}")
        text = str(row["input"])
        if row["text"] != text or len(text) != cfg.seq_len:
            raise AssertionError(f"[{split_name}] text must equal the length-L input.")
        if row["seq_len"] != cfg.seq_len or row["num_items"] != cfg.num_items:
            raise AssertionError(f"[{split_name}] row metadata does not match config.")
        if text in seen_inputs:
            raise AssertionError(f"[{split_name}] duplicate visible input.")
        seen_inputs.add(text)
        if any(symbol not in symbol_to_perm for symbol in text):
            raise AssertionError(f"[{split_name}] input contains a non-permutation symbol.")
        if row["input_ids"] != [symbol_to_id[symbol] for symbol in text]:
            raise AssertionError(f"[{split_name}] input_ids disagree with the symbol table.")

        actions = [symbol_to_perm[symbol] for symbol in text]
        states = reference_states(actions, cfg.num_items)
        state_ids = [perm_to_id[s] for s in states]
        if row["states"] != "".join(symbols[i] for i in state_ids):
            raise AssertionError(f"[{split_name}] states disagree with direct composition.")
        if row["output"] != symbols[state_ids[-1]]:
            raise AssertionError(f"[{split_name}] output must be the final state.")

        labels = row["labels"]
        if len(labels) != cfg.seq_len:
            raise AssertionError(f"[{split_name}] labels must have length L.")
        if cfg.supervision == "dense":
            expected = state_ids
        else:
            expected = [IGNORE_INDEX] * (cfg.seq_len - 1) + [state_ids[-1]]
        if labels != expected:
            raise AssertionError(f"[{split_name}] labels are not the position-aligned states.")

        # Check composition independently: state parity equals the sum of
        # action parities modulo 2.
        running = 0
        for action, state in zip(actions, states):
            running ^= parity[action]
            if parity[state] != running:
                raise AssertionError(f"[{split_name}] state parity breaks the homomorphism.")


class PermutationGenerator(JsonlGeneratorCore):
    enforce_cross_split_unique = True
    show_summary_json = True

    def dataset_dirname(self) -> str:
        cfg = self.cfg
        vocab = f"_V{cfg.vocab_size}" if cfg.vocab_size is not None else ""
        return (
            f"permutation_S{cfg.num_items}_L{cfg.seq_len}_{cfg.supervision}{vocab}"
            f"_N{cfg.dataset_size}_seed{cfg.seed}_jsonl"
        )

    def prepare(self) -> None:
        self.perms = all_permutations(self.cfg.num_items)
        self.symbols = list(_CHAR_POOL[: len(self.perms)])
        self.table = composition_table(self.perms)
        # Tokenizer ids: permutations first, then reserved padding, then [UNK].
        n_reserved = (self.cfg.vocab_size or len(self.perms) + 1) - len(self.perms) - 1
        self.reserved = list(_CHAR_POOL[len(self.perms) : len(self.perms) + n_reserved])

    def generate_rows(self) -> List[Dict[str, object]]:
        rows: List[Dict[str, object]] = []
        seen = set()
        attempts = 0
        max_attempts = max(100_000, 100 * self.cfg.dataset_size)
        while len(rows) < self.cfg.dataset_size and attempts < max_attempts:
            attempts += 1
            row = build_row(self.rng, self.cfg, self.symbols, self.table)
            if row["input"] in seen:
                continue
            seen.add(row["input"])
            rows.append(row)
        if len(rows) != self.cfg.dataset_size:
            raise RuntimeError(
                "Could not sample enough globally unique permutation examples; "
                "increase seq_len or reduce dataset_size."
            )
        return rows

    def verify_split(self, split_name, rows) -> None:
        verify_rows(rows, split_name, self.cfg, self.perms, self.symbols)

    def vocab_files(self, all_rows) -> Dict[str, str]:
        return {"vocab.txt": "".join(self.symbols)}

    def tokenizer_vocab(self, all_rows):
        return list(self.symbols) + self.reserved, []

    def summarize_split(self, rows) -> Dict[str, object]:
        finals = Counter(row["output"] for row in rows)
        odd = sum(permutation_parity(self.perms[self.symbols.index(s)]) * c
                  for s, c in finals.items())
        return {
            "num_examples": len(rows),
            "num_unique_inputs": len({row["input"] for row in rows}),
            "num_supervised_tokens": sum(
                sum(label != IGNORE_INDEX for label in row["labels"]) for row in rows
            ),
            "final_state_count": {
                "distinct": len(finals),
                "min": min(finals.values()) if finals else None,
                "max": max(finals.values()) if finals else None,
            },
            "final_state_odd_fraction": odd / len(rows) if rows else None,
        }

    def summary_config(self, all_rows, out_path) -> Dict[str, object]:
        cfg = self.cfg
        return {
            "task": "permutation_composition",
            "paper": "(How) Do Language Models Track State? (arXiv:2503.02854)",
            "group": f"S{cfg.num_items}",
            "num_items": cfg.num_items,
            "group_order": len(self.perms),
            "seq_len": cfg.seq_len,
            "seq_len_definition": "number of actions L; the identity state_0 is not an input",
            "supervision": cfg.supervision,
            "labels": (
                "labels[t] is the id of state_t = a_1 o ... o a_(t+1) at input position t"
                if cfg.supervision == "dense"
                else "labels[L-1] is the id of the final state; all other positions -100"
            ),
            "update_rule": "state_t[j] = state_{t-1}[a_t[j] - 1], state_0 = identity",
            "action_distribution": "uniform over S_n, identity included",
            "shared_symbols": "actions and states use the same token for a permutation",
            "identity_symbol": self.symbols[0],
            "symbols": {s: "".join(map(str, p)) for s, p in zip(self.symbols, self.perms)},
            "parity": {s: permutation_parity(p) for s, p in zip(self.symbols, self.perms)},
            "chance_accuracy": {"state": 1 / len(self.perms), "parity": 0.5},
            "model_vocab_size_without_unk": len(self.symbols) + len(self.reserved),
            "model_vocab_size": len(self.symbols) + len(self.reserved) + 1,
            "reserved_symbols": "".join(self.reserved),
            "reserved_definition": "tokenizer padding ids that never occur in inputs or labels",
            "dataset_size": cfg.dataset_size,
            "split_spec": cfg.split_spec,
            "splits": self.split_sizes,
            "seed": cfg.seed,
            "text_format": "text == input; output is the final state, metadata only",
            "uniqueness": "visible inputs are unique within and across splits",
            "format": "plain_jsonl",
            "output_path": out_path,
        }

    def report_messages(self, all_rows, out_path) -> List[str]:
        return [
            "Verified: every state recomputed from its input by direct composition.",
            "Verified: state parity equals the running parity of the actions.",
            f"Verified: labels are position-aligned ({self.cfg.supervision} supervision).",
            "Verified: visible inputs are unique within and across splits.",
        ]


def main() -> None:
    PermutationGenerator(parse_args()).run()


if __name__ == "__main__":
    main()

