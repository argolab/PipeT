"""Prepare SlimPajama-6B for training.

1. Run from the repository root:
       python scripts/prepare_slimpajama.py
2. Find the training and validation files in data/slimpajama/train/ and val/.
3. Train with a config from configs/slimpajama/.

The script downloads the data, links the files into the split directories,
and trains tokenizer_bpe1000.json on the training text. Use --out to change
the output directory. --tokenizer-shards N limits tokenizer training to N files.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipet.tokenizer import iter_parquet_texts, train_bpe_tokenizer  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("data/slimpajama"))
    ap.add_argument("--vocab-size", type=int, default=1000)
    ap.add_argument("--tokenizer-shards", type=int, default=None,
                    help="fit the tokenizer on this many training shards (default: all 48)")
    args = ap.parse_args()

    from huggingface_hub import snapshot_download

    snapshot = Path(snapshot_download("DKYoon/SlimPajama-6B", repo_type="dataset",
                                      allow_patterns=["data/*.parquet"], local_dir=args.out / "hf"))
    for split, prefix in (("train", "train-"), ("val", "validation-")):
        (args.out / split).mkdir(parents=True, exist_ok=True)
        for shard in sorted((snapshot / "data").glob(f"{prefix}*.parquet")):
            link = args.out / split / shard.name
            if not link.exists():
                os.symlink(shard.resolve(), link)
    train_shards = sorted((args.out / "train").glob("*.parquet"))
    tok_path = args.out / f"tokenizer_bpe{args.vocab_size}.json"
    if not tok_path.exists():
        train_bpe_tokenizer(iter_parquet_texts(train_shards[: args.tokenizer_shards]), args.vocab_size, str(tok_path))
    print(f"train shards: {len(train_shards)}, tokenizer: {tok_path}")


if __name__ == "__main__":
    main()
