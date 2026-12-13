"""Reproducibility, device selection, and single-writer checkpoint utilities."""

import json
import os
import random
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
import yaml


def configure_cache_env(nas_cache_root="/data/nas-hdd/wangshijie/CorrectivePermutation/cache"):
    """Use existing writable NAS cache directories without creating or overriding any."""
    for variable, directory in (
        ("HF_HOME", "huggingface"), ("TORCH_HOME", "torch"),
        ("MPLCONFIGDIR", "matplotlib"),
    ):
        path = Path(nas_cache_root) / directory
        if path.is_dir() and os.access(path, os.W_OK):
            os.environ.setdefault(variable, str(path))


def seed_everything(seed: int) -> np.random.Generator:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    return np.random.default_rng(seed)


def resolve_device(requested: str | None) -> str:
    fallback = "cuda:0" if torch.cuda.is_available() and torch.cuda.device_count() else "cpu"
    if requested is None:
        return fallback
    try:
        device = torch.device(requested)
    except (RuntimeError, ValueError):
        if str(requested).startswith("cuda"):
            return fallback
        raise ValueError(f"Invalid device: {requested!r}") from None
    if device.type == "cuda":
        index = device.index if device.index is not None else 0
        return f"cuda:{index}" if fallback != "cpu" and index < torch.cuda.device_count() else fallback
    if device.type == "mps" and not torch.backends.mps.is_available():
        return fallback
    return str(device)


def load_yaml_config(path):
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot JSON-serialize {type(value).__name__}")


def _repair_tail(handle):
    """Remove only a torn final record; preserve a valid unterminated record."""
    handle.seek(0, os.SEEK_END)
    end = handle.tell()
    if not end:
        return
    # Locate the last nonempty line without reading the entire checkpoint.
    pos = end - 1
    handle.seek(pos)
    if handle.read(1) == b"\n":
        pos -= 1
    while pos >= 0:
        handle.seek(pos)
        if handle.read(1) == b"\n":
            break
        pos -= 1
    start = pos + 1
    handle.seek(start)
    tail = handle.read()
    try:
        if tail.strip():
            json.loads(tail)
    except (ValueError, UnicodeDecodeError):
        handle.seek(start)
        handle.truncate()
    else:
        handle.seek(0, os.SEEK_END)
        if not tail.endswith(b"\n"):
            handle.write(b"\n")


def append_jsonl(path, record):
    """Append and fsync one record, recovering a torn tail after a crash.

    This is a single-writer API; concurrent writers require external locking.
    Serialize before opening so serialization errors never alter the checkpoint.
    """
    encoded = (json.dumps(record, default=_json_default, allow_nan=False) + "\n").encode("utf-8")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        _repair_tail(handle)
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())


def _hashable(value):
    if isinstance(value, list):
        return tuple(_hashable(item) for item in value)
    if isinstance(value, dict):
        return tuple(sorted((key, _hashable(item)) for key, item in value.items()))
    return value


def load_completed_keys(path, key_fields: Sequence[str]) -> set[tuple]:
    """Read complete JSONL records; ignore only a malformed final line.

    Corruption in earlier lines and missing key fields raise, rather than
    silently dropping completed work. A missing checkpoint yields an empty set.
    """
    path = Path(path)
    if not path.exists():
        return set()
    keys = set()
    with path.open("rb") as handle:
        line = handle.readline()
        while line:
            following = handle.readline()
            if line.strip():
                try:
                    record = json.loads(line)
                except (ValueError, UnicodeDecodeError):
                    if following:
                        raise ValueError(f"Corrupt interior JSONL record in {path}") from None
                    break
                keys.add(tuple(_hashable(record[field]) for field in key_fields))
            line = following
    return keys
