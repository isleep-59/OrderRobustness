"""Offline ImageNet labels and region conventions."""

import json
from functools import lru_cache
from pathlib import Path
import re
import numpy as np
from torchvision.models import ResNet50_Weights
from src.solvers.permutation_ops import _nonnegative_int, _region

# Metadata ships with torchvision; accessing it never downloads model weights.
imagenet_classes = list(ResNet50_Weights.IMAGENET1K_V1.meta["categories"])


@lru_cache(maxsize=32)
def _load_synset_json(resolved_path: str, mtime_ns: int) -> dict[str, int]:
    with open(resolved_path, encoding="utf-8") as handle:
        mapping = json.load(handle)
    result = {}
    for key, value in mapping.items():
        synset, label = (key, int(value)) if re.fullmatch(r"n\d{8}", key) else (value[0], int(key))
        if not re.fullmatch(r"n\d{8}", synset) or not 0 <= label < 1000:
            raise ValueError("Invalid ImageNet synset mapping")
        result[synset] = label
    return result


@lru_cache(maxsize=1)
def _builtin_synsets() -> dict[str, int]:
    from timm.data import ImageNetInfo
    return {synset: index for index, synset in enumerate(ImageNetInfo().label_names())}


@lru_cache(maxsize=32)
def _load_val_labels(resolved_path: str, mtime_ns: int) -> dict[str, str]:
    # Preserve first-match semantics and validate labels only when requested.
    result = {}
    with open(resolved_path, encoding="utf-8") as handle:
        for line in handle:
            parts = line.split()
            if len(parts) == 2:
                result.setdefault(Path(parts[0]).name, parts[1])
    return result


def load_synset_to_idx(mapping_file_path=None) -> dict[str, int]:
    candidates = ([Path(mapping_file_path)] if mapping_file_path is not None else []) + [
        Path("datasets/imagenet_synset_to_idx.json"), Path("datasets/imagenet_class_index.json"),
    ]
    for path in candidates:
        if not path.is_file():
            continue
        resolved = path.resolve()
        return _load_synset_json(str(resolved), resolved.stat().st_mtime_ns)
    return _builtin_synsets()


def _val_label(path, filename):
    if not path.is_file():
        return None
    resolved = path.resolve()
    value = _load_val_labels(str(resolved), resolved.stat().st_mtime_ns).get(filename)
    if value is None:
        return None
    label = int(value)
    if not 0 <= label < 1000:
        raise ValueError("val.txt labels must be zero-based ImageNet indices")
    return label


def get_label_from_path(image_path, class_mapping_file_path=None) -> int | None:
    """Resolve explicit metadata, val.txt, then ImageFolder synset/integer folders.

    val.txt is a whitespace-separated filename/zero-based-label file. Unknown
    paths return None; no network request or image file read is performed.
    """
    image = Path(image_path)
    filename = re.sub(r"_n\d{8}(?=\.[^.]+$)", "", image.name)
    if class_mapping_file_path is not None:
        metadata = Path(class_mapping_file_path)
        if metadata.suffix.lower() == ".json":
            label = load_synset_to_idx(metadata).get(image.parent.name)
        else:
            label = _val_label(metadata, filename)
        if label is not None:
            return label
    for path in dict.fromkeys([image.parent / "val.txt", image.parent.parent / "val.txt",
                               Path("datasets/val.txt"), Path("val.txt")]):
        label = _val_label(path, filename)
        if label is not None:
            return label
    parent = image.parent.name
    if re.fullmatch(r"n\d{8}", parent):
        return load_synset_to_idx().get(parent)
    if parent.isdigit() and 0 <= int(parent) < 1000:
        return int(parent)
    return None


def normalize_regime_name(regime: str) -> str:
    aliases = {"global": "global", "v": "global", "background_only": "background_only",
               "foreground_locked": "background_only", "b": "background_only",
               "object_only": "object_only", "intra_object": "object_only", "o": "object_only"}
    try:
        return aliases[regime.strip().lower()]
    except (KeyError, AttributeError):
        raise ValueError(f"Unknown regime: {regime!r}") from None


def resolve_movable_region(num_patches: int, regime: str, fg_indices=None) -> np.ndarray:
    num_patches = _nonnegative_int(num_patches, "num_patches")
    regime = normalize_regime_name(regime)
    all_indices = np.arange(num_patches, dtype=np.int64)
    if regime == "global":
        return all_indices
    if fg_indices is None:
        raise ValueError("Foreground indices are required for a restricted regime")
    foreground = _region(num_patches, fg_indices)
    return foreground if regime == "object_only" else np.setdiff1d(all_indices, foreground)
