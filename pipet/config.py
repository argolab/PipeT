"""Training and evaluation settings.

1. Start with the defaults below.
2. Load a YAML file from configs/.
3. Apply command-line changes, for example:
       python -m pipet.train config=configs/perm_comp/pipet.yaml name=my_run optim.lr=1e-3
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

from omegaconf import OmegaConf


@dataclass
class ModelConfig:
    name: str = "pipet"  # pipet | transformer_pp | dense_gru
    vocab_size: int = -1  # filled in from the tokenizer by the trainer
    dim: int = 256
    n_layers: int = 4
    n_heads: int = 4
    ffn_dim: Optional[int] = None  # feed-forward width (None: 4 * dim)
    max_seqlen: int = 512  # position table length; the trainer sets it to data.seq_len
    norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    # PipeT settings (ignored by the other models)
    readout_layer: int = 1  # layer at which a stream predicts its token; the previous token enters one layer below
    chunk_size: int = 16  # steps compiled together
    checkpoint_chunks: bool = False  # recompute chunks during backward to save memory
    compile_steps: Optional[bool] = None  # compile groups of steps (None: enabled on CUDA)
    compile_mode: Optional[str] = None  # torch.compile mode, e.g. reduce-overhead


@dataclass
class TokenizerArgs:
    path: Optional[str] = None  # tokenizer JSON file


@dataclass
class DataArgs:
    root_dir: str = ""
    sources: Dict[str, float] = field(default_factory=dict)  # source directory -> sampling weight
    file_format: str = "parquet"  # parquet (text files) | synthetic (token IDs in JSONL)
    batch_size: int = 32
    seq_len: int = 512
    seed: int = 42
    add_bos: bool = True
    add_eos: bool = True
    val_lines: int = 0  # skip this many rows at the start of each training file
    prefetch_size: int = 64  # batches buffered and shuffled ahead of the trainer
    load_async: bool = True
    tokenizer: TokenizerArgs = field(default_factory=TokenizerArgs)


@dataclass
class OptimConfig:
    lr: float = 3e-4
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    warmup: int = 200
    lr_min_ratio: float = 0.0
    clip: float = 1.0
    lr_schedule: str = "cosine"  # cosine | wsd (warmup-stable-decay)
    wsd_decay_frac: float = 0.2
    wsd_decay_kind: str = "cosine"  # cosine | linear | sqrt
    grad_spike_threshold: float = 0.0  # skip updates whose grad norm exceeds this (0: off)
    max_consecutive_skips: int = 50  # abort after this many skipped updates in a row


@dataclass
class LoggingConfig:
    freq: int = 10
    save_freq: int = 0  # checkpoint every this many steps (0: only at the end)
    keep_last: int = 0  # rolling checkpoints kept (0: keep all)
    keep_every: int = 0  # checkpoints at multiples of this are always kept


@dataclass
class EvalConfig:
    freq: int = 0  # validation loss every this many steps (0: off)
    tokens: int = 1_048_576  # validation tokens per GPU
    sources: Dict[str, float] = field(default_factory=dict)


@dataclass
class TrainArgs:
    name: str = "run"
    dump_dir: str = "runs"
    seed: int = 42
    steps: int = 1000
    grad_acc_steps: int = 1
    compile: bool = False  # torch.compile the whole model
    precision: str = "fp32"  # fp32 | tf32 | bf16 (autocast; parameters stay fp32)
    resume: bool = True  # continue from the newest checkpoint in the run directory
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataArgs = field(default_factory=DataArgs)
    optim: OptimConfig = field(default_factory=OptimConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)


def load_train_args(argv=None) -> TrainArgs:
    """Load defaults, then config=FILE, then command-line changes."""
    cli = OmegaConf.from_cli(argv)
    file_cfg = OmegaConf.load(cli.pop("config"))
    cfg = OmegaConf.merge(OmegaConf.structured(TrainArgs()), file_cfg, cli)
    for section in ("data", "eval"):  # Replace sources when supplied on the command line.
        if section in cli and "sources" in cli[section]:
            cfg[section].sources = cli[section].sources
    return OmegaConf.to_object(cfg)


def load_run_config(path) -> TrainArgs:
    """Load the config.yaml a run wrote into its directory."""
    return OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(TrainArgs()), OmegaConf.load(path)))


def dump_config(args: TrainArgs, path) -> None:
    OmegaConf.save(OmegaConf.structured(args), path)
