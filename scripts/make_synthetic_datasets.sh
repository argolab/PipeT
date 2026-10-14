#!/bin/bash
# Prepare the synthetic datasets for the PipeT paper.
# 1. Run from the repository root: bash scripts/make_synthetic_datasets.sh [output_dir]
# 2. Use a config from configs/perm_comp/ or configs/mqar/ to train.
# 3. Evaluate validation checkpoints, then test the chosen checkpoint.
# Several generators run at once; each holds its full dataset in memory.
# For one small trial, copy a generator command and reduce --dataset_size.
set -eu
OUT=${1:-data/synthetic}
PY=${PYTHON:-python}
mkdir -p "$OUT"

# Permutation composition (Li, Guo & Andreas 2025): three or five items.
# Length 100: 998,000 train, 1,000 validation, and 1,000 test examples.
# Length 200: 1,000 validation and 1,000 test examples; no training examples.
# Label every position with its state. Both tokenizers contain 128 token IDs.
for n in 3 5; do
  $PY data_generators/generate_permutation.py --num_items $n --seq_len 100 --dataset_size 1000000 \
    --splits 998/1/1 --seed 0 --supervision dense --vocab_size 128 --output_dir "$OUT" &
  $PY data_generators/generate_permutation.py --num_items $n --seq_len 200 --dataset_size 2000 \
    --splits 0/1/1 --seed 1 --supervision dense --vocab_size 128 --output_dir "$OUT" &
done
wait

# MQAR (Arora et al. 2023): 128 possible keys and 128 possible values.
# Length 256: compare 4, 8, 16, 32, and 64 pairs.
# Each dataset has 1,000,000 train, 1,000 validation, and 1,000 test examples.
for d in 4 8 16 32 64; do
  $PY data_generators/generate_mqar.py --seq_len 256 --vocab_size 128 --num_kv_pairs $d \
    --dataset_size 1002000 --splits 1000/1/1 --power_a 0.1 --seed 0 --output_dir "$OUT" &
done
wait
# Compare input lengths with four pairs per example.
for len in 16 32 64 128; do
  $PY data_generators/generate_mqar.py --seq_len $len --vocab_size 128 --num_kv_pairs 4 \
    --dataset_size 1002000 --splits 1000/1/1 --power_a 0.1 --seed 0 --output_dir "$OUT" &
done
wait
echo "wrote synthetic datasets to $OUT"
