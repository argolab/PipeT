"""Evaluate saved checkpoints on a synthetic task.

1. Run from the repository root:
       python -m pipet.eval_accuracy runs/pipet_permcomp_S5 --split validation
2. Select a checkpoint using validation results.
3. Evaluate it with --split test --steps STEP. Add --per-position for curves.
   Add --sources DATASET_DIR to also score a dataset under data.root_dir.
4. Read <run_dir>/evals/<split>.jsonl (one appended line per checkpoint).

Accuracy is measured over scored positions, the last scored position, and
whole examples. Labels of -100 are ignored. Permutation results also include
even/odd parity accuracy. Predictions are not fed back as inputs.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch

from pipet.config import load_run_config
from pipet.models import build_model
from pipet.train import checkpoint_steps


def parity_table(src_dir: Path, vocab_size: int, device) -> torch.Tensor | None:
    """Parity (0/1) of every permutation token id, -1 elsewhere; None for other tasks."""
    cfg_path = src_dir / "generation_config.json"
    if not cfg_path.exists():
        return None
    gen = json.loads(cfg_path.read_text())
    if gen.get("task") != "permutation_composition":
        return None
    table = torch.full((vocab_size,), -1, dtype=torch.long, device=device)
    for i, symbol in enumerate(gen["symbols"]):
        table[i] = int(gen["parity"][symbol])
    return table


def load_rows(path: Path, max_samples: int):
    rows = []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if any(label != -100 for label in rec["labels"]):
                rows.append((rec["input_ids"], rec["labels"]))
            if len(rows) >= max_samples:
                break
    return rows


@torch.no_grad()
def score_source(model, src_dir: Path, split: str, device, max_samples: int, batch_size: int, per_position: bool, vocab_size: int):
    rows = load_rows(src_dir / f"{split}.jsonl", max_samples)
    if not rows:
        return None
    by_len = defaultdict(list)
    for inputs, labels in rows:
        by_len[len(inputs)].append((inputs, labels))
    max_len = max(by_len)
    parity = parity_table(src_dir, vocab_size, device)
    pos_correct = torch.zeros(max_len, dtype=torch.long, device=device)
    pos_total, pos_prefix_ok, pos_parity = [torch.zeros_like(pos_correct) for _ in range(3)]
    correct = total = final = strict = final_parity = 0
    for length, group in by_len.items():
        for i in range(0, len(group), batch_size):
            chunk = group[i : i + batch_size]
            inputs = torch.tensor([x for x, _ in chunk], dtype=torch.long, device=device)
            labels = torch.tensor([y for _, y in chunk], dtype=torch.long, device=device)
            preds = model(input_ids=inputs)["logits"].argmax(-1)
            supervised = labels != -100
            hit = (preds == labels) & supervised
            correct += hit.sum().item()
            total += supervised.sum().item()
            last = length - 1 - supervised.flip(-1).int().argmax(-1)  # each row's last supervised position
            final += hit.gather(1, last[:, None]).sum().item()
            strict += (hit == supervised).all(-1).sum().item()
            if parity is not None:
                par_hit = (parity[preds] == parity[labels.clamp(min=0)]) & supervised
                final_parity += par_hit.gather(1, last[:, None]).sum().item()
                pos_parity[:length] += par_hit.sum(0)
            pos_correct[:length] += hit.sum(0)
            pos_total[:length] += supervised.sum(0)
            ok_so_far = (hit | ~supervised).long().cumprod(dim=1).bool()
            pos_prefix_ok[:length] += (ok_so_far & supervised).sum(0)
    out = {"n_examples": len(rows), "answer_accuracy": correct / total,
           "answer_final_accuracy": final / len(rows), "answer_strict_accuracy": strict / len(rows)}
    if parity is not None:
        out["answer_final_parity_accuracy"] = final_parity / len(rows)
    if per_position:
        n = pos_total.tolist()
        curve = lambda counts: [c / k if k else None for c, k in zip(counts.tolist(), n)]
        out["position_n"] = n
        out["position_accuracy"] = curve(pos_correct)
        out["prefix_all_correct"] = curve(pos_prefix_ok)
        if parity is not None:
            out["position_parity_accuracy"] = curve(pos_parity)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--split", default="validation", choices=["validation", "test", "train"])
    ap.add_argument("--sources", nargs="*", default=[], help="extra dataset dirs under data.root_dir")
    ap.add_argument("--steps", type=int, nargs="*", help="checkpoint steps to score (default: all)")
    ap.add_argument("--max-samples", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--per-position", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    cfg = load_run_config(run_dir / "config.yaml")
    cfg.model.compile_steps = False  # Disable PipeT compilation because CUDA graphs reuse output storage.
    model = build_model(cfg.model).to(args.device).eval()
    sources = list(cfg.data.sources) + [s for s in args.sources if s not in cfg.data.sources]
    steps = args.steps or checkpoint_steps(run_dir)
    out_dir = run_dir / "evals"
    out_dir.mkdir(exist_ok=True)
    for step in steps:
        ckpt = torch.load(run_dir / f"checkpoint_step_{step}.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        record = {"step": step}
        for src in sources:
            m = score_source(model, Path(cfg.data.root_dir) / src, args.split, args.device, args.max_samples,
                             args.batch_size, args.per_position, cfg.model.vocab_size)
            if m is None:
                continue
            record[src] = m
            print(f"step {step:>7} {src}: accuracy={m['answer_accuracy']:.4f} final={m['answer_final_accuracy']:.4f} "
                  f"strict={m['answer_strict_accuracy']:.4f} (n={m['n_examples']})")
        with open(out_dir / f"{args.split}.jsonl", "a") as f:
            f.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
