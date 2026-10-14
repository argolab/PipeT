"""Load data selected by data.file_format.

- parquet: read the text column, split files across GPUs, join tokenized
  documents into seq_len windows, then buffer and shuffle batches.
- synthetic: read input_ids and labels from train.jsonl into memory,
  then shuffle examples each time through the dataset.

Each batch has shape [batch_size, seq_len, 2]: inputs in [..., 0], labels in
[..., 1]. Labels of -100 are ignored. The returned state saves the data
position for checkpoint resume.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
from copy import deepcopy
from functools import partial
from multiprocessing import Event, Process, Queue
from pathlib import Path
from queue import Empty, Full
from typing import Any, Dict, Iterator, Optional

import numpy as np

from pipet.config import DataArgs
from pipet.tokenizer import build_tokenizer

logger = logging.getLogger(__name__)

IGNORE_INDEX = -100


# --------------------------------------------------------------------------- #
# parquet corpora
# --------------------------------------------------------------------------- #
def read_parquet(file_path: str, row_index: int, block_size: int, offset: int, current_iter: int):
    """Yield (text, state) for rows r >= row_index with r % block_size == offset."""
    import pyarrow.parquet as pq

    current_row = 0
    for batch in pq.ParquetFile(file_path).iter_batches(columns=["text"]):
        batch_end = current_row + len(batch)
        if batch_end <= row_index:
            current_row = batch_end
            continue
        for local_idx, text in enumerate(batch.column("text").to_pylist()):
            row = current_row + local_idx
            if row >= row_index and row % block_size == offset:
                yield text, dict(
                    file_path=file_path, row_index=row + 1, block_size=block_size,
                    offset=offset, current_iter=current_iter,
                )
        current_row = batch_end


def loop_on_files(states: list, file_idx: int, first_row: int):
    """Cycle forever over this rank's shards, resuming each from its stored position."""
    states = list(states)
    idx = file_idx
    while True:
        for text, file_state in read_parquet(**states[idx]):
            states[idx] = file_state
            yield text, dict(states=list(states), file_idx=idx)
        states[idx] = dict(states[idx], row_index=first_row, current_iter=states[idx]["current_iter"] + 1)
        idx = (idx + 1) % len(states)


def shard_files(dataset_dir: str, rank: int, world_size: int, first_row: int) -> list:
    files = sorted(str(p) for p in Path(dataset_dir).glob("*.parquet"))
    assert files, f"no parquet shards in {dataset_dir}"

    def state(path, block_size, offset):
        return dict(file_path=path, row_index=first_row, block_size=block_size, offset=offset, current_iter=0)

    if len(files) >= world_size:  # each rank owns whole shards
        return [state(f, 1, 0) for f in files[rank::world_size]]
    assert world_size % len(files) == 0, "world size must be a multiple of the shard count"
    per_file = world_size // len(files)  # ranks sharing a shard read interleaved rows
    return [state(files[rank // per_file], per_file, rank % per_file)]


def choose_source(source_to_iterator: Dict[str, Iterator], source_to_state: dict, sources: Dict[str, float], rng_state):
    names, weights = list(sources), np.array(list(sources.values()), dtype=float)
    weights = weights / weights.sum()
    rng = np.random.default_rng()
    rng.bit_generator.state = rng_state
    while True:
        name = names[rng.choice(len(names), p=weights)]
        text, state = next(source_to_iterator[name])
        source_to_state = {**source_to_state, name: state}
        yield text, dict(sources=sources, source_to_state=source_to_state, rng_state=rng.bit_generator.state)


def tokenize(iterator, tokenizer_path: str, add_bos: bool, add_eos: bool):
    tokenizer = build_tokenizer(tokenizer_path)
    for text, state in iterator:
        yield tokenizer.encode(text, add_bos=add_bos, add_eos=add_eos), dict(
            it_state=state, path=tokenizer_path, add_bos=add_bos, add_eos=add_eos
        )


def get_empty_buffer_state(start_token: int, states: list) -> dict:
    """State from which the packer refills an empty buffer: rewind to the document holding start_token."""
    seq_to_resume_from = -1
    while start_token < 0:
        seq_to_resume_from -= 1
        start_token += states[seq_to_resume_from]["seq_len"]
    resume_state = deepcopy(states[seq_to_resume_from])
    resume_state["start_token"] = start_token
    del states[:seq_to_resume_from]
    resume_state.pop("seq_len", None)
    return resume_state


def pack_tokens(iterator, empty_buffer_state: dict):
    """Concatenate documents and yield [seq_len, 2] windows of (token, next token)."""
    buffer, states = [], []
    seq_len = empty_buffer_state["output_seq_len"]
    start_token = empty_buffer_state["start_token"]
    previous_state = empty_buffer_state["it_state"]
    buffer_size = seq_len + 1
    for i, (tokens, state) in enumerate(iterator):
        if i == 0 and start_token >= len(tokens):
            start_token = 0
        sample_is_read = False
        while not sample_is_read:
            n = min(buffer_size - len(buffer), len(tokens) - start_token)
            buffer.extend(tokens[start_token : start_token + n])
            start_token += n
            states.append(dict(start_token=start_token, seq_len=n, it_state=previous_state, output_seq_len=seq_len))
            if len(buffer) == buffer_size:
                out = np.lib.stride_tricks.sliding_window_view(np.array(buffer), 2, axis=0)  # [seq_len, 2]
                empty_buffer_state = get_empty_buffer_state(start_token - 1, states)
                buffer = buffer[seq_len:]
                yield out, empty_buffer_state
            if start_token == len(tokens):
                start_token = 0
                sample_is_read = True
                previous_state = state


def batch_and_shuffle(loader, batch_size: int, prefetch_size: int, seq_len: int, state: dict):
    """Buffer prefetch_size batches, shuffle windows within the buffer, yield batches."""
    buffer = -np.ones((prefetch_size * batch_size, seq_len, 2), dtype=np.int64)
    rng = np.random.default_rng()
    rng.bit_generator.state = state["rng_state"]
    seq_idx = state["seq_idx"]
    assert 0 <= seq_idx < prefetch_size
    it_state, rng_state = state["it_state"], state["rng_state"]
    for i in range(prefetch_size * batch_size):
        buffer[i], next_it_state = next(loader)
    rng.shuffle(buffer, axis=0)
    for i in range(seq_idx * batch_size):
        buffer[i], _ = next(loader)
    idx = seq_idx
    while True:
        if idx == prefetch_size - 1:
            it_state, rng_state = next_it_state, rng.bit_generator.state
        state = dict(it_state=it_state, seq_idx=(idx + 1) % prefetch_size, rng_state=rng_state,
                     batch_size=batch_size, prefetch_size=prefetch_size)
        yield buffer[idx * batch_size : (idx + 1) * batch_size].copy(), state
        for i in range(batch_size):
            buffer[idx * batch_size + i], pack_state = next(loader)
        if idx == prefetch_size - 1:
            next_it_state = pack_state
            rng.shuffle(buffer, axis=0)
        idx = (idx + 1) % prefetch_size


def init_parquet_state(args: DataArgs, rank: int, world_size: int) -> dict:
    source_to_state = {
        src: dict(states=shard_files(os.path.join(args.root_dir, src), rank, world_size, args.val_lines), file_idx=0)
        for src in args.sources
    }
    choice_state = dict(sources=dict(args.sources), source_to_state=source_to_state,
                        rng_state=np.random.default_rng((args.seed, rank, world_size)).bit_generator.state)
    tok_state = dict(it_state=choice_state, path=args.tokenizer.path, add_bos=args.add_bos, add_eos=args.add_eos)
    pack_state = dict(start_token=0, it_state=tok_state, output_seq_len=args.seq_len)
    return dict(it_state=pack_state, seq_idx=0,
                rng_state=np.random.default_rng((args.seed + 1, rank, world_size)).bit_generator.state,
                batch_size=args.batch_size, prefetch_size=args.prefetch_size)


@contextlib.contextmanager
def build_parquet_loader(args: DataArgs, state: dict):
    pack_state = state["it_state"]
    tok_state = pack_state["it_state"]
    choice_state = tok_state["it_state"]
    source_iters = {
        src: loop_on_files(s["states"], s["file_idx"], args.val_lines)
        for src, s in choice_state["source_to_state"].items()
    }
    it = choose_source(source_iters, choice_state["source_to_state"], choice_state["sources"], choice_state["rng_state"])
    it = tokenize(it, tok_state["path"], tok_state["add_bos"], tok_state["add_eos"])
    it = pack_tokens(it, pack_state)
    it = batch_and_shuffle(it, state["batch_size"], state["prefetch_size"], pack_state["output_seq_len"], state)
    yield it
    for src_it in source_iters.values():
        src_it.close()
    it.close()


def _feed(queue: Queue, stop: Any, builder):
    with builder() as it:
        for item in it:
            while not stop.is_set():
                try:
                    queue.put(item, timeout=0.1)
                    break
                except Full:
                    pass
            if stop.is_set():
                break


@contextlib.contextmanager
def async_iterator(buffer_size: int, builder):
    """Run the loader in a producer process."""
    queue, stop = Queue(maxsize=buffer_size), Event()
    producer = Process(target=_feed, args=(queue, stop, builder))
    producer.start()

    def consume():
        while producer.exitcode is None:
            try:
                yield queue.get(timeout=0.1)
            except Empty:
                pass
        raise RuntimeError("data loader process exited")

    consumer = consume()
    try:
        yield consumer
    finally:
        stop.set()
        consumer.close()
        producer.join(timeout=0.2)
        if producer.exitcode is None:
            producer.kill()


# --------------------------------------------------------------------------- #
# synthetic tasks (pretokenized, fixed length)
# --------------------------------------------------------------------------- #
def load_synthetic_split(src_dir: Path, split: str = "train"):
    """(input_ids [N, L], labels [N, L]) int32 arrays; the train split is cached on disk."""
    rows = src_dir / f"{split}.jsonl"
    cache = src_dir / f"_{split}_tokens.npz"
    stat = rows.stat()
    key = f"{stat.st_size}:{int(stat.st_mtime)}"
    if cache.exists():
        with np.load(cache) as z:
            if str(z["key"]) == key:
                return z["input_ids"], z["labels"]
    inputs, labels = [], []
    with open(rows) as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                inputs.append(rec["input_ids"])
                labels.append(rec["labels"])
    assert len({len(x) for x in inputs}) == 1, "synthetic examples must share one length"
    inputs, labels = np.asarray(inputs, dtype=np.int32), np.asarray(labels, dtype=np.int32)
    if split == "train":
        try:
            tmp = cache.with_suffix(f".{os.getpid()}.tmp.npz")
            np.savez(tmp, input_ids=inputs, labels=labels, key=key)
            os.replace(tmp, cache)
        except OSError as e:
            logger.warning("could not write %s: %s", cache, e)
    return inputs, labels


def init_synthetic_state(args: DataArgs, rank: int, world_size: int) -> dict:
    return dict(seed=args.seed, epoch=0, cursor=0, rank=rank, world_size=world_size)


@contextlib.contextmanager
def build_synthetic_loader(args: DataArgs, state: dict):
    (src,) = args.sources
    inputs, labels = load_synthetic_split(Path(args.root_dir) / src)
    n, length = inputs.shape
    if length != args.seq_len:
        logger.info("synthetic examples are %d tokens; batches use that length, not data.seq_len", length)
    bsz, rank, world_size = args.batch_size, state["rank"], state["world_size"]
    local = (n // (bsz * world_size)) * bsz  # whole batches only; the tail of an epoch is dropped
    assert local > 0, "fewer examples than one global batch"

    def iterate():
        epoch, cursor = state["epoch"], state["cursor"]
        while True:
            perm = np.random.default_rng(state["seed"] + epoch).permutation(n)[: local * world_size][rank::world_size]
            while cursor + bsz <= local:
                idx = perm[cursor : cursor + bsz]
                cursor += bsz
                yield np.stack([inputs[idx], labels[idx]], axis=-1).astype(np.int64), dict(
                    state, epoch=epoch, cursor=cursor
                )
            epoch, cursor = epoch + 1, 0

    yield iterate()


# --------------------------------------------------------------------------- #
# entry points
# --------------------------------------------------------------------------- #
def init_dataloader_state(args: DataArgs, rank: int, world_size: int) -> dict:
    if args.file_format == "synthetic":
        return init_synthetic_state(args, rank, world_size)
    if args.file_format == "parquet":
        return init_parquet_state(args, rank, world_size)
    raise ValueError(f"data.file_format must be parquet or synthetic, got {args.file_format!r}")


def build_dataloader(args: DataArgs, state: Optional[dict] = None):
    """Context manager yielding an iterator of (batch [B, T, 2], state)."""
    if args.file_format == "synthetic":
        return build_synthetic_loader(args, state)
    builder = partial(build_parquet_loader, args, state)
    return async_iterator(args.prefetch_size, builder) if args.load_async else builder()
