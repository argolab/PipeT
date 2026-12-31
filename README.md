# PipeT

Code for the paper: "Pipelined Transformers: Fast Autoregressive Generation Through Increased Parallelism".
Project website: https://argolab.github.io/pipet/

We release an implementation of the Pipelined Transformer (PipeT) and comparisons with Transformer++ and DenseGRU.
Experiments cover language modeling, key/value recall (MQAR) and permutation composition.

## Setup

1. Use Python 3.10+ and PyTorch 2.4+ with CUDA support for GPU training.
2. From the repository root, install dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

3. Run the commands below from the repository root. Training accepts a config file
   and `key=value` changes, such as `seed=1` or `optim.lr=1e-3`.
   Available settings are in [`pipet/config.py`](pipet/config.py).
   Use a different `name` for each run; training resumes an existing run by default.

## Language Modeling 

We train on [SlimPajama-6B](https://huggingface.co/datasets/DKYoon/SlimPajama-6B), a subset of the Pile.

1. Download the data and train a tokenizer with 1,000 tokens:

   ```bash
   python scripts/prepare_slimpajama.py
   ```

   This creates `data/slimpajama/train/`, `val/`, and `tokenizer_bpe1000.json`.

2. Train PipeT:

   ```bash
   python -m pipet.train config=configs/slimpajama/pipet_4m.yaml
   ```

   The PipeT configs are the paper's: `pipet_4m`, `pipet_6m`, `pipet_15m`,
   `pipet_30m`, `pipet_60m`, `pipet_100m` and `pipet_200m`, each trained on
   about 20 tokens per parameter with 64 sequences per step.

3. Train Transformer++:

   ```bash
   python -m pipet.train config=configs/slimpajama/transformer_pp_r1.yaml
   ```

   Choose `r1` through `r5` for increasing model sizes (about 6.5M to 100M
   parameters). These configs use a budget of 40 tokens per parameter.
   For a shorter run, resume from the checkpoint listed in its config header.
   For example, after the base run has saved step 6,348:

   ```bash
   mkdir -p runs/transformer_pp_r1_d10
   cp runs/transformer_pp_r1/checkpoint_step_6348.pt runs/transformer_pp_r1_d10/
   python -m pipet.train config=configs/slimpajama/transformer_pp_r1_d10.yaml
   ```

   Use a new destination directory. Keep the same GPU count and batch size as
   the base run. `_d10` resumes at 20% of the base run and finishes at 25%;
   `_d20` resumes at 40% and finishes at 50%. Each reduces the learning rate
   over its last 20% of total steps.

4. Read `val_loss` in `runs/<name>/metrics.jsonl`. Validation runs every
   `eval.freq` steps and at the end, using about `eval.tokens` tokens per GPU.

For multiple GPUs, divide the config's `data.batch_size` by the GPU count to
keep the same total batch size. For example, PipeT 100M uses 64 sequences per step:

```bash
torchrun --nproc_per_node=4 -m pipet.train \
    config=configs/slimpajama/pipet_100m.yaml data.batch_size=16
```

## Synthetic tasks

1. Generate datasets for permutations composition and MQAR:

   ```bash
   bash scripts/make_synthetic_datasets.sh
   ```

   This writes to `data/synthetic/`. 
   For a small trial, reduce `--dataset_size` and set the training
   `data.batch_size` below the number of training examples.

2. Train PipeT on permutations of five items (S5):

   ```bash
   python -m pipet.train config=configs/perm_comp/pipet.yaml \
       name=pipet_permcomp_S5_lr1e-3_s0 optim.lr=1e-3 seed=0
   ```

3. Evaluate saved checkpoints on validation data to choose the learning rate
   and checkpoint:

   ```bash
   python -m pipet.eval_accuracy runs/pipet_permcomp_S5_lr1e-3_s0 --split validation
   ```

4. Evaluate the chosen checkpoint on test data, including sequences of length 200.
   Replace `STEP` with the selected checkpoint step:

   ```bash
   python -m pipet.eval_accuracy runs/pipet_permcomp_S5_lr1e-3_s0 \
       --split test --steps STEP --per-position \
       --sources permutation_S5_L200_dense_V128_N2000_seed1_jsonl
   ```

   Results are appended to `runs/<name>/evals/<split>.jsonl`.
   Evaluation uses up to 1,000 examples per source by default (`--max-samples`).

### Other settings

Choose a config from `configs/perm_comp/` or `configs/mqar/` for each model.
All synthetic configs train for 50,000 steps with 512 sequences per step on one GPU.
The data script generates MQAR sets with 4, 8, 16, 32, and 64 pairs at length 256,
and lengths 16, 32, 64, and 128 with 4 pairs. Each has 1,000,000 training,
1,000 validation, and 1,000 test examples. For the length comparison, also set
`data.seq_len` to the dataset length. For the DenseGRU width comparison, set
`model.dim` to 64, 128, or 256.

### Reading accuracy results

| Field | Meaning |
| --- | --- |
| `answer_accuracy` | Fraction of scored positions with the correct answer |
| `answer_final_accuracy` | Fraction of examples with the last scored answer correct |
| `answer_strict_accuracy` | Fraction of examples with every scored answer correct |
| `position_accuracy` | Accuracy at each position; requires `--per-position` |
| `prefix_all_correct` | Fraction correct at all scored positions so far; requires `--per-position` |

Permutation results also report whether the predicted state's even/odd parity
is correct. Labels of `-100` are ignored. Answers are scored from the supplied
input sequence; predicted answers are not fed back into the model.

## Run files and settings

- Each run saves `config.yaml`, `metrics.jsonl`, and `checkpoint_step_*.pt`
  under `<dump_dir>/<name>/` (default: `runs/<name>/`).
- PipeT compiles groups of `model.chunk_size` steps on CUDA. The first pass
  can take longer. Set `model.compile_steps=false` to disable this.
- `compile=true` compiles the whole model.
- `model.readout_layer` is the layer at which PipeT predicts a token; the
  previous token enters one layer below. The SlimPajama configs read out at
  layer 1 (one layer) or 2; the synthetic configs at layer 1.
- `precision=fp32`, `tf32`, or `bf16` controls training arithmetic. SlimPajama
  and DenseGRU configs use `fp32` (`tf32` for PipeT 200M); synthetic PipeT and
  Transformer++ use `bf16`.

## Files

| Path | Purpose |
| --- | --- |
| `pipet/pipet.py` | PipeT model |
| `pipet/transformer_pp.py`, `pipet/dense_gru.py` | Comparison models |
| `pipet/train.py`, `pipet/eval_accuracy.py` | Training and synthetic evaluation |
| `pipet/data.py`, `pipet/tokenizer.py` | Data loading and tokenization |
| `data_generators/`, `scripts/` | Data preparation |
| `configs/` | Experiment settings |

## License

Parts of this code were adapted from Meta's [Lingua](https://github.com/facebookresearch/lingua) repository,
which is distributed under the BSD 3-Clause License.