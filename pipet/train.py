"""Train PipeT, Transformer++, or DenseGRU.

1. Prepare the data using the steps in README.md.
2. Run from the repository root:
       python -m pipet.train config=configs/perm_comp/pipet.yaml name=my_run
3. Read <dump_dir>/<name>/metrics.jsonl and evaluate the saved checkpoints.

The run also saves config.yaml and checkpoint_step_*.pt.
Repeat the command to resume the latest checkpoint.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import random
import time
from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

from pipet.config import TrainArgs, dump_config, load_train_args
from pipet.data import build_dataloader, init_dataloader_state
from pipet.models import build_model
from pipet.tokenizer import build_tokenizer

logger = logging.getLogger(__name__)


@dataclass
class DistContext:
    rank: int
    local_rank: int
    world_size: int
    device: torch.device

    @property
    def distributed(self) -> bool:
        return self.world_size > 1


def setup_distributed() -> DistContext:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")
    if world_size > 1:
        dist.init_process_group(backend="nccl" if device.type == "cuda" else "gloo", init_method="env://")
    return DistContext(rank, local_rank, world_size, device)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def reduce_mean(value: torch.Tensor, ctx: DistContext) -> torch.Tensor:
    if not ctx.distributed:
        return value
    value = value.detach().clone()
    dist.all_reduce(value, op=dist.ReduceOp.SUM)
    return value / ctx.world_size


def build_lr_lambda(total_steps, warmup, min_ratio, schedule, wsd_decay_frac, wsd_decay_kind):
    """Increase the learning rate at the start, then reduce it.

    cosine: reduce after warmup.
    wsd: hold steady, then reduce over the last wsd_decay_frac of steps.
    """
    if schedule not in ("cosine", "wsd"):
        raise ValueError(f"optim.lr_schedule must be cosine or wsd, got {schedule!r}")
    decay_start = warmup if schedule == "cosine" else max(warmup, total_steps - max(1, round(wsd_decay_frac * total_steps)))

    def lr_lambda(step: int) -> float:
        if warmup > 0 and step < warmup:
            return (step + 1) / warmup
        if step < decay_start:
            return 1.0
        progress = min(max((step - decay_start) / max(1, total_steps - decay_start), 0.0), 1.0)
        if schedule == "wsd" and wsd_decay_kind == "linear":
            shape = 1.0 - progress
        elif schedule == "wsd" and wsd_decay_kind == "sqrt":
            shape = 1.0 - math.sqrt(progress)
        else:
            shape = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * shape

    return lr_lambda


def checkpoint_steps(run_dir: Path) -> list[int]:
    return sorted(int(p.stem.rsplit("_", 1)[1]) for p in run_dir.glob("checkpoint_step_*.pt"))


def save_checkpoint(args, model, optimizer, scheduler, step, run_dir, ctx, data_state) -> None:
    # Save the data position for each GPU so resume continues from the next batch.
    states = [None] * ctx.world_size if ctx.rank == 0 else None
    if ctx.distributed:
        dist.gather_object(data_state, states, dst=0)
    else:
        states = [data_state]
    if ctx.rank != 0:
        return
    base = model.module if isinstance(model, DDP) else model
    base = getattr(base, "_orig_mod", base)
    ckpt = {"step": step, "world_size": ctx.world_size, "model": base.state_dict(),
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "data_loader_states": states}
    path = run_dir / f"checkpoint_step_{step}.pt"
    tmp = run_dir / f".checkpoint_step_{step}.pt.tmp"
    torch.save(ckpt, tmp)
    os.replace(tmp, path)
    logger.info("saved %s", path)
    keep_last, keep_every = args.logging.keep_last, args.logging.keep_every
    if keep_last > 0:
        for old in checkpoint_steps(run_dir)[:-keep_last]:
            if keep_every > 0 and old % keep_every == 0:
                continue
            (run_dir / f"checkpoint_step_{old}.pt").unlink(missing_ok=True)


def load_checkpoint(model, optimizer, scheduler, run_dir, ctx) -> tuple[int, Any]:
    """Resume from the newest checkpoint; returns (step, this rank's data state or None)."""
    steps = checkpoint_steps(run_dir)
    if not steps:
        return 0, None
    path = run_dir / f"checkpoint_step_{steps[-1]}.pt"
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    base = model.module if isinstance(model, DDP) else model
    base = getattr(base, "_orig_mod", base)
    base.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    scheduler.load_state_dict(ckpt["scheduler"])
    for state in optimizer.state.values():
        for k, v in state.items():
            if isinstance(v, torch.Tensor):
                state[k] = v.to(ctx.device)
    data_state = None
    if ckpt.get("world_size") == ctx.world_size and ckpt.get("data_loader_states"):
        data_state = ckpt["data_loader_states"][ctx.rank]
    else:
        logger.warning("world size changed or no data cursors in %s: data stream restarts", path)
    logger.info("resumed from %s at step %d", path, ckpt["step"])
    return int(ckpt["step"]), data_state


@torch.no_grad()
def run_validation(args: TrainArgs, model: nn.Module, ctx: DistContext) -> float:
    """Mean loss over a fixed slice of the validation sources (same windows every call)."""
    val_args = replace(args.data, sources=dict(args.eval.sources), load_async=False)
    state = init_dataloader_state(val_args, ctx.rank, ctx.world_size)
    n_batches = max(1, args.eval.tokens // (args.data.batch_size * args.data.seq_len))
    was_training = model.training
    model.eval()
    total = torch.zeros((), device=ctx.device)
    with build_dataloader(val_args, state) as loader:
        for _ in range(n_batches):
            batch = torch.as_tensor(next(loader)[0], device=ctx.device)
            total += model(input_ids=batch[:, :, 0], labels=batch[:, :, 1])["loss"]
    model.train(was_training)
    return (reduce_mean(total, ctx) / n_batches).item()


def validate_args(args: TrainArgs) -> None:
    for src in list(args.data.sources) + list(args.eval.sources):
        if not os.path.isdir(os.path.join(args.data.root_dir, src)):
            raise FileNotFoundError(f"data source not found: {os.path.join(args.data.root_dir, src)}")
    if args.eval.freq > 0 and not args.eval.sources:
        raise ValueError("eval.freq > 0 needs eval.sources")
    if args.precision not in ("fp32", "tf32", "bf16"):
        raise ValueError("precision must be fp32, tf32 or bf16")
    args.model.max_seqlen = args.data.seq_len
    args.model.vocab_size = build_tokenizer(args.data.tokenizer.path).n_words


def train(args: TrainArgs) -> None:
    ctx = setup_distributed()
    logging.basicConfig(level=logging.INFO if ctx.rank == 0 else logging.WARNING,
                        format="%(asctime)s | %(levelname)s | %(message)s")
    set_seed(args.seed + ctx.rank)
    validate_args(args)
    torch.backends.cuda.matmul.allow_tf32 = args.precision == "tf32"
    torch.backends.cudnn.allow_tf32 = args.precision == "tf32"

    run_dir = Path(args.dump_dir) / args.name
    if ctx.rank == 0:
        run_dir.mkdir(parents=True, exist_ok=True)
        dump_config(args, run_dir / "config.yaml")
    if ctx.distributed:
        dist.barrier()

    model = build_model(args.model).to(ctx.device)
    logger.info("%s with %s parameters", args.model.name, f"{sum(p.numel() for p in model.parameters()):,}")
    if args.compile:
        model = torch.compile(model)
    if ctx.distributed:
        model = DDP(model, device_ids=[ctx.local_rank] if ctx.device.type == "cuda" else None)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.optim.lr, betas=(args.optim.beta1, args.optim.beta2),
                                  eps=args.optim.eps, weight_decay=args.optim.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, build_lr_lambda(
        args.steps, args.optim.warmup, args.optim.lr_min_ratio, args.optim.lr_schedule,
        args.optim.wsd_decay_frac, args.optim.wsd_decay_kind))

    step, data_state = 0, init_dataloader_state(args.data, ctx.rank, ctx.world_size)
    if args.resume:
        step, resumed = load_checkpoint(model, optimizer, scheduler, run_dir, ctx)
        data_state = resumed if resumed is not None else data_state
    logger.info("training %s: steps=%d batch=%d x %d ranks x %d acc, seq_len=%d",
                args.name, args.steps, args.data.batch_size, ctx.world_size, args.grad_acc_steps, args.data.seq_len)

    with ExitStack() as stack:
        loader = stack.enter_context(build_dataloader(args.data, data_state))
        metrics = stack.enter_context(open(run_dir / "metrics.jsonl", "a")) if ctx.rank == 0 else None
        model.train()
        optimizer.zero_grad(set_to_none=True)
        skips, tokens, log_start = 0, 0, time.time()
        autocast = torch.autocast(ctx.device.type, dtype=torch.bfloat16, enabled=args.precision == "bf16")
        while step < args.steps:
            for acc in range(args.grad_acc_steps):
                batch_np, data_state = next(loader)
                batch = torch.as_tensor(batch_np, device=ctx.device)
                last = acc == args.grad_acc_steps - 1
                no_sync = model.no_sync() if ctx.distributed and not last else contextlib.nullcontext()
                with no_sync, autocast:
                    loss = model(input_ids=batch[:, :, 0], labels=batch[:, :, 1])["loss"] / args.grad_acc_steps
                loss.backward()
                tokens += batch.shape[0] * batch.shape[1]
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.optim.clip)
            spike = args.optim.grad_spike_threshold > 0 and grad_norm > args.optim.grad_spike_threshold
            if not torch.isfinite(grad_norm) or spike:
                # Skip this update; stop after too many consecutive skips.
                skips += 1
                logger.warning("grad_norm=%.3e at step %d; skipping update (%d in a row)", float(grad_norm), step, skips)
                optimizer.zero_grad(set_to_none=True)
                if skips >= args.optim.max_consecutive_skips:
                    raise RuntimeError(f"{skips} consecutive skipped updates at step {step}")
                continue
            skips = 0
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1

            if step % args.logging.freq == 0 or step == 1 or step == args.steps:
                loss_val = reduce_mean(loss.detach() * args.grad_acc_steps, ctx).item()
                elapsed = max(time.time() - log_start, 1e-6)
                record = {"step": step, "loss": loss_val, "grad_norm": float(grad_norm),
                          "lr": optimizer.param_groups[0]["lr"],
                          "tokens_per_sec": tokens * ctx.world_size / elapsed}
                if ctx.rank == 0:
                    logger.info("step=%d/%d loss=%.4f grad_norm=%.3f lr=%.2e tok/s=%.0f",
                                step, args.steps, loss_val, record["grad_norm"], record["lr"], record["tokens_per_sec"])
                    print(json.dumps(record), file=metrics, flush=True)
                tokens, log_start = 0, time.time()

            if args.eval.freq > 0 and (step % args.eval.freq == 0 or step == args.steps):
                val_loss = run_validation(args, model, ctx)
                if ctx.rank == 0:
                    logger.info("validation @ step %d: loss=%.5f", step, val_loss)
                    print(json.dumps({"step": step, "val_loss": val_loss}), file=metrics, flush=True)
                log_start = time.time()

            if args.logging.save_freq > 0 and step % args.logging.save_freq == 0 and step < args.steps:
                save_checkpoint(args, model, optimizer, scheduler, step, run_dir, ctx, data_state)

        save_checkpoint(args, model, optimizer, scheduler, step, run_dir, ctx, data_state)
    logger.info("done at step %d", step)
    if ctx.distributed:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    train(load_train_args())
