import json
import os
import random

import numpy as np
import pytest
import torch

from src.utils import (
    configure_cache_env, seed_everything, resolve_device, load_yaml_config,
    append_jsonl, load_completed_keys,
)
from src.data import imagenet_classes, load_synset_to_idx, get_label_from_path, normalize_regime_name, resolve_movable_region


def test_cache_environment_only_existing_and_never_overrides(tmp_path, monkeypatch):
    root = tmp_path / "cache"
    (root / "huggingface").mkdir(parents=True)
    (root / "torch").mkdir()
    for key in ("HF_HOME", "TORCH_HOME", "MPLCONFIGDIR"):
        monkeypatch.delenv(key)
    monkeypatch.setenv("TORCH_HOME", str(tmp_path / "user_choice"))
    configure_cache_env(root)
    assert os.environ["HF_HOME"] == str(root / "huggingface")
    assert os.environ["TORCH_HOME"] == str(tmp_path / "user_choice")
    assert "MPLCONFIGDIR" not in os.environ
    assert not (root / "matplotlib").exists()

    # Shared NAS cache owned by another user (read-only) must fall back cleanly.
    monkeypatch.delenv("HF_HOME")
    monkeypatch.setattr(os, "access", lambda p, mode: False)
    configure_cache_env(root)
    assert "HF_HOME" not in os.environ


def test_reproducible_seeds():
    rng = seed_everything(42)
    first = (random.random(), np.random.random(), torch.rand(3), rng.random(3))
    rng = seed_everything(42)
    second = (random.random(), np.random.random(), torch.rand(3), rng.random(3))
    assert first[:2] == second[:2]
    torch.testing.assert_close(first[2], second[2])
    np.testing.assert_array_equal(first[3], second[3])


def test_cuda_device_fallbacks(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    for requested in [None, "cuda", "cuda:0", "cuda:8", "cuda:-1", "cpu"]:
        assert resolve_device(requested) == "cpu"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    assert resolve_device("cuda:1") == "cuda:1"
    assert resolve_device("cuda:2") == "cuda:0"
    assert resolve_device(None) == "cuda:0"
    assert resolve_device("cpu") == "cpu"


def test_yaml_and_numpy_jsonl_resume(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text("model: toy\nradii: [0, 2, 4]\ncache: true\n")
    assert load_yaml_config(config) == {"model": "toy", "radii": [0, 2, 4], "cache": True}
    path = tmp_path / "checkpoints" / "audit.jsonl"
    assert load_completed_keys(path, ["image", "seed"]) == set()
    append_jsonl(path, {"image": "a", "seed": np.int64(3), "margin": np.float32(1.5),
                        "permutation": np.array([1, 0]), "fooled": np.bool_(True), "list": [np.int32(2)]})
    record = json.loads(path.read_text())
    assert record == {"image": "a", "seed": 3, "margin": 1.5, "permutation": [1, 0], "fooled": True, "list": [2]}
    append_jsonl(path, {"image": "b", "seed": 3})
    assert load_completed_keys(path, ["image", "seed"]) == {("a", 3), ("b", 3)}


@pytest.mark.parametrize("tail", [b'{"image":', b'{"image":\n', b'{"image":"\xff', b'{"image":"b"}'])
def test_crash_tail_is_ignored_and_repaired_before_append(tmp_path, tail):
    path = tmp_path / "resume.jsonl"
    append_jsonl(path, {"image": "a"})
    with path.open("ab") as handle:
        handle.write(tail)
    expected = {("a",), ("b",)} if tail == b'{"image":"b"}' else {("a",)}
    assert load_completed_keys(path, ["image"]) == expected
    append_jsonl(path, {"image": "c"})
    assert load_completed_keys(path, ["image"]) == expected | {("c",)}
    assert path.read_bytes().endswith(b"\n")
    assert all(isinstance(json.loads(line), dict) for line in path.read_text().splitlines())


def test_resume_rejects_interior_corruption_and_serialization_is_atomic(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"image":"a"}\n{bad}\n{"image":"b"}\n')
    with pytest.raises(ValueError, match="interior"):
        load_completed_keys(path, ["image"])
    old = path.read_bytes()
    with pytest.raises(TypeError):
        append_jsonl(path, {"bad": object()})
    assert path.read_bytes() == old


def test_standard_classes_and_offline_synsets():
    assert len(imagenet_classes) == 1000
    assert imagenet_classes[0] == "tench" and imagenet_classes[-1] == "toilet tissue"
    mapping = load_synset_to_idx()
    assert len(mapping) == 1000 and mapping["n01440764"] == 0 and mapping["n01443537"] == 1
    assert get_label_from_path("val/n01443537/image.JPEG") == 1
    assert get_label_from_path("val/999/image.JPEG") == 999
    assert get_label_from_path("val/1000/image.JPEG") is None
    assert get_label_from_path("unlabeled/image.JPEG") is None


@pytest.mark.parametrize("filename,mapping", [
    ("imagenet_synset_to_idx.json", {"n01440764": 7}),
    ("imagenet_class_index.json", {"7": ["n01440764", "tench"]}),
])
def test_both_imagenet_mapping_formats(tmp_path, filename, mapping):
    # This datasets directory is under tmp_path, never the repository symlink.
    directory = tmp_path / "datasets"
    directory.mkdir()
    path = directory / filename
    path.write_text(json.dumps(mapping))
    assert load_synset_to_idx() == {"n01440764": 7}
    assert load_synset_to_idx(path) == {"n01440764": 7}
    assert get_label_from_path("val/n01440764/test.JPEG") == 7
    assert get_label_from_path("val/n01440764/test.JPEG", path) == 7


def test_val_txt_file_mapping_and_legacy_synset_suffix(tmp_path):
    path = tmp_path / "val.txt"
    path.write_text("ILSVRC2012_val_00000001.JPEG 65\nfolder/image.JPEG 9\n")
    assert get_label_from_path(tmp_path / "images/ILSVRC2012_val_00000001.JPEG") == 65
    assert get_label_from_path("images/ILSVRC2012_val_00000001_n01440764.JPEG", path) == 65
    assert get_label_from_path("9/image.JPEG") == 9


@pytest.mark.parametrize("alias,canonical", [("V", "global"), ("global", "global"),
    ("B", "background_only"), ("foreground_locked", "background_only"), ("background_only", "background_only"),
    ("O", "object_only"), ("intra_object", "object_only"), ("object_only", "object_only")])
def test_regime_aliases_and_regions(alias, canonical):
    assert normalize_regime_name(alias) == canonical
    result = resolve_movable_region(6, alias, [4, 1])
    expected = {"global": [0, 1, 2, 3, 4, 5], "background_only": [0, 2, 3, 5], "object_only": [1, 4]}
    np.testing.assert_array_equal(result, expected[canonical])
    assert result.dtype == np.int64


def test_regime_validation():
    with pytest.raises(ValueError):
        normalize_regime_name("invalid")
    with pytest.raises(ValueError):
        resolve_movable_region(16, "B")
    with pytest.raises(ValueError):
        resolve_movable_region(16, "O", [16])
    assert len(resolve_movable_region(16, "O", [])) == 0
