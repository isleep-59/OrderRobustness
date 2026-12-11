"""Offline integration tests. All images, annotations, and artifacts use tmp_path."""

import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch
from timm.models.vision_transformer import VisionTransformer

from src.analysis import (
    evaluate_same_k_controls, evaluate_transfer_pair, analyze_spatial_mechanisms,
    summarize_k_star, paired_wilcoxon, save_four_panel_figure,
)
from src.data import PatchManager, get_label_from_path, load_synset_to_idx
from src.data import imagenet_utils
from src.models import ModelEvaluator
from src.solvers import (
    build_solver, BudgetedRandomSolver, SimulatedAnnealingSolver,
    PMXRepairGASolver, SparseMemeticGASolver, HillClimbingSolver,
)
from src.solvers.permutation_ops import cycles_to_permutation, hamming_distance, validate_permutation
from experiments.common import read_records, read_config, accuracy_summary
from experiments import (
    build_clean_manifest, exp0_smoke_gate, exp1_k_sweep_and_controls,
    exp2_subspace_locking, exp3_solver_benchmark, exp5_transfer_and_anatomy,
)
import run


@pytest.fixture
def tiny_evaluator():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        model = VisionTransformer(img_size=32, patch_size=8, embed_dim=24,
                                  depth=1, num_heads=3, num_classes=3)
        with torch.no_grad():
            model.head.bias[0] = 3.0  # Reliable clean-correct examples, no weights downloaded.
    return ModelEvaluator(model=model, pretrained=False, device="cpu", eval_batch_size=4)


@pytest.fixture
def synthetic_dataset(tmp_path):
    folder = tmp_path / "images" / "n01440764"
    folder.mkdir(parents=True)
    boxes = tmp_path / "boxes"
    boxes.mkdir()
    rng = np.random.default_rng(17)
    for i in range(2):
        Image.fromarray(rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)).save(folder / f"img{i}.JPEG")
        (boxes / f"img{i}.xml").write_text(
            "<annotation><size><width>32</width><height>32</height></size>"
            "<object><bndbox><xmin>0</xmin><ymin>0</ymin><xmax>16</xmax><ymax>32</ymax>"
            "</bndbox></object></annotation>")
    return folder.parent, boxes


@pytest.fixture
def synthetic_manifest(tmp_path, synthetic_dataset, tiny_evaluator):
    dataset, boxes = synthetic_dataset
    path = tmp_path / "manifest.json"
    manifest = build_clean_manifest.main([
        "--dataset-path", str(dataset), "--bbox-dir", str(boxes), "--num-samples", "2",
        "--output", str(path), "--no-pretrained", "--device", "cpu"], evaluator=tiny_evaluator)
    assert len(manifest["samples"]) == 2
    return path


def changed_file(path, text):
    stamp = path.stat().st_mtime_ns
    path.write_text(text)
    os.utime(path, ns=(stamp + 1_000_000_000, stamp + 1_000_000_000))


def test_imagenet_json_cache_hits_resolved_paths_and_invalidation(tmp_path):
    path = tmp_path / "classes.json"
    path.write_text('{"n01440764": 0}')
    alias = tmp_path / "alias.json"
    alias.symlink_to(path)
    imagenet_utils._load_synset_json.cache_clear()
    assert load_synset_to_idx(path)["n01440764"] == 0
    assert get_label_from_path("n01440764/a.jpg", alias) == 0
    info = imagenet_utils._load_synset_json.cache_info()
    assert (info.misses, info.hits) == (1, 1)
    changed_file(path, '{"2": ["n01440764", "tench"]}')
    assert load_synset_to_idx(path)["n01440764"] == 2
    assert imagenet_utils._load_synset_json.cache_info().misses == 2


def test_val_cache_hits_invalidation_and_first_match(tmp_path):
    path = tmp_path / "val.txt"
    path.write_text("folder/a.JPEG 4\na.JPEG 9\nb.JPEG 8\nbad.JPEG invalid\n")
    imagenet_utils._load_val_labels.cache_clear()
    for _ in range(8):
        assert get_label_from_path("images/a_n01440764.JPEG", path) == 4
    info = imagenet_utils._load_val_labels.cache_info()
    assert info.misses == 1 and info.hits == 7
    changed_file(path, "a.JPEG 6\nb.JPEG 2\n")
    assert get_label_from_path("images/a.JPEG", path) == 6
    assert get_label_from_path("images/b.JPEG", path) == 2
    assert imagenet_utils._load_val_labels.cache_info().misses == 2


@pytest.mark.parametrize("name,cls,local", [
    ("random", BudgetedRandomSolver, None), ("budgeted_random", BudgetedRandomSolver, None),
    ("sa", SimulatedAnnealingSolver, None), ("simulated_annealing", SimulatedAnnealingSolver, None),
    ("hill_climbing", HillClimbingSolver, None), ("hc", HillClimbingSolver, None),
    ("pmx_repair", PMXRepairGASolver, None), ("pmx_ga", PMXRepairGASolver, None),
    ("sparse_ga", SparseMemeticGASolver, False), ("sparse_memetic_ga", SparseMemeticGASolver, True),
])
def test_solver_factory_names(name, cls, local):
    solver = build_solver(name)
    assert isinstance(solver, cls)
    if local is not None:
        assert solver.enable_local_search is local


def test_solver_factory_kwargs_and_errors():
    assert build_solver("random", batch_size=3).batch_size == 3
    assert build_solver("sparse_ga", pop_size=6, num_elites=1).pop_size == 6
    with pytest.raises(ValueError, match="Unknown solver"):
        build_solver("unknown")
    with pytest.raises(ValueError, match="fixes"):
        build_solver("sparse_ga", enable_local_search=True)


def test_same_k_controls_real_vit_and_forwards(tiny_evaluator):
    pm = PatchManager(tiny_evaluator.transform, 32, 8)
    patches = torch.randn(16, 3, 8, 8)
    original = patches.clone()
    perm = cycles_to_permutation(16, [(0, 1)])
    seen = []
    hook = tiny_evaluator.model.register_forward_pre_hook(lambda model, args: seen.append(len(args[0])))
    try:
        report = evaluate_same_k_controls(tiny_evaluator, pm, patches, 0, perm)
    finally:
        hook.remove()
    assert seen == [1, 1]
    assert report["displaced_count"] == 2 and report["displaced_indices"] == [0, 1]
    assert report["same_k_mask_correct"] is True and report["same_k_drop_correct"] is True
    assert isinstance(report["same_k_mask_margin"], float)
    assert isinstance(report["same_k_drop_pred"], int)
    assert len(tiny_evaluator.model.patch_drop._forward_pre_hooks) == 0
    torch.testing.assert_close(patches, original)


def test_same_k_mask_uses_original_slots_and_unsupported_drop(make_budget):
    budget = make_budget()
    report = evaluate_same_k_controls(budget.evaluator, budget.patch_manager, budget.original_patches,
                                      0, cycles_to_permutation(16, [(0, 1)]))
    assert report["same_k_drop_correct"] is None and report["same_k_drop_margin"] is None
    assert budget.nfe_used == 0 and len(budget.evaluator.model.seen) == 1
    np.testing.assert_array_equal(budget.evaluator.model.seen[0], [0, 0, *range(2, 16)])


@pytest.mark.parametrize("k", [0, 2, 4])
def test_transfer_exact_distance_pairing_and_zero_search(k, make_budget):
    budget = make_budget()
    perm = cycles_to_permutation(16, [(0, 1)] * bool(k) + ([(2, 3)] if k == 4 else []))
    result = evaluate_transfer_pair(budget.evaluator, budget.patch_manager, budget.original_patches,
                                   0, perm, np.arange(4), 7, np.random.default_rng(8))
    assert result["clean_correct"] and budget.nfe_used == 0
    assert len(budget.evaluator.model.seen) == 9
    for candidate in budget.evaluator.model.seen[2:]:
        validate_permutation(candidate.astype(int), 16, np.arange(4))
        assert hamming_distance(candidate) == k
    if k == 0:
        assert result["transfer_fooled"] is False
        assert result["paired_random_fooled_rate"] == 0
        assert result["delta_true_prob"] == pytest.approx(0)
        assert result["paired_delta_true_prob"] == pytest.approx(0, abs=1e-7)
    else:
        assert result["transfer_fooled"] is True and result["delta_true_prob"] > 0
    assert result["paired_delta_true_prob"] == pytest.approx(result["clean_true_prob"] - result["paired_random_mean_true_prob"])


def test_transfer_rejects_invalid_region_and_trials(make_budget):
    budget = make_budget()
    args = (budget.evaluator, budget.patch_manager, budget.original_patches, 0, cycles_to_permutation(16, [(0, 1)]))
    with pytest.raises(ValueError):
        evaluate_transfer_pair(*args, movable_region=np.arange(8, 16))
    with pytest.raises(ValueError):
        evaluate_transfer_pair(*args, paired_trials=0)


def test_spatial_distances_importance_and_foreground():
    perm = cycles_to_permutation(16, [(0, 1), (2, 14), (4, 5)])
    report = analyze_spatial_mechanisms(perm, 4, -np.arange(16), np.array([0, 1, 4]))
    assert report["mean_jump_dist"] == pytest.approx(5 / 3)
    assert report["max_jump_dist"] == 3
    assert report["top_importance_hit_fraction"] == pytest.approx(2 / 6)
    assert report["top_importance_enrichment"] == pytest.approx((2 / 6) / (2 / 16))
    for key in ("fg_to_fg", "bg_to_bg", "fg_bg_cross"):
        assert report[f"{key}_count"] == 2
        assert report[f"{key}_fraction"] == pytest.approx(1 / 3)
    empty = analyze_spatial_mechanisms(np.arange(16), 4, np.zeros(16), np.array([], dtype=int))
    assert all(value == 0 for value in empty.values())
    with pytest.raises(ValueError):
        analyze_spatial_mechanisms(perm, 3)
    with pytest.raises(ValueError):
        analyze_spatial_mechanisms(perm, 4, np.ones(15))


def test_censored_k_star_full_denominator_and_quantiles():
    result = summarize_k_star([2, 4, None, None, None], [0, 2, 4, 32])
    assert result["total_samples"] == 5 and result["uncensored_count"] == 2
    assert result["censored_count"] == 3 and result["censored_rate"] == .6
    assert result["cdf"] == {"0": 0., "2": .2, "4": .4, "32": .4}
    assert result["q25"] == 4 and result["median"] is None and result["q75"] is None
    assert result["uncensored_mean"] == 3
    assert summarize_k_star([None, None])["cdf"]["32"] == 0
    assert summarize_k_star([])["median"] is None
    assert summarize_k_star([])["censored_rate"] is None
    assert summarize_k_star([2, 4, 6, None])["median"] == 4
    assert summarize_k_star([2, np.inf])["censored_count"] == 1
    with pytest.raises(ValueError):
        summarize_k_star([float("nan")])


def test_paired_wilcoxon_safe_zero_and_known_values():
    assert paired_wilcoxon([1, 2], [1, 2]) == {"statistic": 0., "pvalue": 1., "median_diff": 0., "n_nonzero": 0}
    result = paired_wilcoxon([2, 4, 6, 8, 10], [1, 2, 3, 4, 5], "greater")
    assert result["n_nonzero"] == 5 and result["median_diff"] == 3
    assert result["pvalue"] == pytest.approx(1 / 32)
    assert paired_wilcoxon([], [])["pvalue"] is None
    for x, y in (([1], []), ([np.inf], [1])):
        with pytest.raises(ValueError):
            paired_wilcoxon(x, y)


def test_four_panel_png_and_exact_random_radius(tmp_path, tiny_evaluator):
    pm = PatchManager(tiny_evaluator.transform, 32, 8)
    output = tmp_path / "figures" / "diagnostic.png"
    result = save_four_panel_figure(output, tiny_evaluator, pm, torch.zeros(16, 3, 8, 8),
                                    0, cycles_to_permutation(16, [(0, 1)]), class_names=["a", "b", "c"],
                                    rng=np.random.default_rng(4))
    assert result["k"] == 2 and len(result["panels"]) == 4
    assert hamming_distance(result["random_perm"]) == 2
    assert all(panel["correct"] and panel["top1_probability"] > 0 for panel in result["panels"])
    with Image.open(output) as image:
        assert image.format == "PNG" and image.width > image.height * 3
    zero = save_four_panel_figure(tmp_path / "identity.png", tiny_evaluator, pm, torch.zeros(16, 3, 8, 8), 0, np.arange(16))
    assert hamming_distance(zero["random_perm"]) == 0


def test_config_inheritance():
    root = Path(__file__).resolve().parents[1]
    for filename, name in (("base_deit_tiny.yaml", "tiny"), ("deit_small.yaml", "small"), ("deit_base.yaml", "base")):
        config = read_config(root / "configs" / filename)
        assert config["model_name"] == f"deit_{name}_patch16_224"
        assert config["K"] == 8 and config["Q"] == 2000 and config["pretrained"] is True


def test_manifest_bbox_global_resume_and_intersection(tmp_path, synthetic_dataset, tiny_evaluator):
    dataset, boxes = synthetic_dataset
    args = ["--dataset-path", str(dataset), "--num-samples", "2", "--output", str(tmp_path / "global.json")]
    global_manifest = build_clean_manifest.main(args, evaluator=tiny_evaluator)
    assert len(global_manifest["samples"]) == 2
    for sample in global_manifest["samples"]:
        assert sample["bbox_available"] is False and sample["fg_indices"] is None and sample["bbox_patch_ratio"] is None
    assert build_clean_manifest.main([*args, "--resume"], evaluator=tiny_evaluator) == global_manifest
    bbox_manifest = build_clean_manifest.main([
        *args[:-2], "--output", str(tmp_path / "bbox.json"), "--bbox-dir", str(boxes)], evaluator=tiny_evaluator)
    for sample in bbox_manifest["samples"]:
        assert sample["bbox_available"] and sample["size_bucket"] == "medium"
        assert sample["bbox_patch_ratio"] == .5 and len(sample["fg_indices"]) == 8
    with torch.no_grad():
        tiny_evaluator.model.head.bias[1] = 10
    rejected = build_clean_manifest.main([
        *args[:-2], "--output", str(tmp_path / "reject.json"), "--models", "one", "two"],
        evaluator={"one": tiny_evaluator, "two": tiny_evaluator})
    assert rejected["samples"] == []


def test_manifest_class_balances_accepted_samples(tmp_path, synthetic_dataset, tiny_evaluator):
    dataset, _ = synthetic_dataset
    second = dataset / "n01443537"
    second.mkdir()
    Image.new("RGB", (32, 32), (255, 255, 255)).save(second / "white.jpg")
    # Predict by brightness; retain a real timm evaluator for the other integration tests.
    class Brightness(torch.nn.Module):
        def forward(self, images):
            score = images.mean((1, 2, 3)) - 1
            return torch.stack((-score, score), -1)
    model = ModelEvaluator(model=Brightness(), image_size=32, patch_size=8, device="cpu")
    result = build_clean_manifest.main(["--dataset-path", str(dataset), "--num-samples", "2",
                                       "--output", str(tmp_path / "balanced.json")], evaluator=model)
    assert sorted(s["true_label"] for s in result["samples"]) == [0, 1]


REQUIRED = {"image_id", "image_path", "synset", "true_label", "bbox_patch_ratio", "model", "regime_R", "K", "Q",
            "problem", "solver", "clean_margin", "best_margin", "fooled", "hamming_dist", "same_k_mask_correct",
            "same_k_drop_correct", "k_star", "nfe_used", "wall_time_sec", "displaced_cycles"}


def test_run_manifest_resume_and_changed_semantic_key(tmp_path, synthetic_manifest, tiny_evaluator):
    output = tmp_path / "run"
    args = ["--mode", "manifest", "--manifest", str(synthetic_manifest), "--K", "2", "--Q", "7",
            "--output-dir", str(output), "--save-perms", "--save-vis", "--device", "cpu", "--no-pretrained"]
    result = run.main(args, evaluator=tiny_evaluator)
    rows = read_records(output / "records.jsonl")
    assert len(rows) == result["total_records"] == 2
    for row in rows:
        assert REQUIRED <= row.keys() and row["nfe_used"] <= 7 and row["hamming_dist"] <= 2
        validate_permutation(np.load(output / row["perm_path"]), 16, max_k=2)
        assert (output / row["visualization_path"]).exists()
    before = (output / "records.jsonl").read_bytes()
    run.main([*args, "--resume"], evaluator=tiny_evaluator)
    assert (output / "records.jsonl").read_bytes() == before
    run.main([*args, "--resume", "--K", "4"], evaluator=tiny_evaluator)
    assert len(read_records(output / "records.jsonl")) == 4
    with pytest.raises(FileExistsError):
        run.main(args, evaluator=tiny_evaluator)


def test_run_single_dataset_skips_and_config_precedence(tmp_path, synthetic_dataset, tiny_evaluator):
    dataset, _ = synthetic_dataset
    image = next(dataset.glob("*/*.JPEG"))
    config_path = tmp_path / "config.yaml"
    config_path.write_text("K: 6\nQ: 10\npretrained: true\n")
    output = tmp_path / "single"
    args = ["--config", str(config_path), "--mode", "single", "--image-path", str(image),
            "--true-label", "1", "--K", "0", "--Q", "3", "--output-dir", str(output), "--no-pretrained"]
    run.main(args, evaluator=tiny_evaluator, config={"Q": 5})
    row = read_records(output / "records.jsonl")[0]
    assert row["status"] == "skipped_clean_misclassified" and row["nfe_used"] == 0
    assert row["K"] == 0 and row["Q"] == 3 and row["pretrained"] is False
    run.main([*args, "--resume", "--include-misclassified"], evaluator=tiny_evaluator)
    row = read_records(output / "records.jsonl")[-1]
    assert row["status"] == "completed" and row["k_star"] == 0
    run.main(["--mode", "dataset", "--dataset-path", str(dataset), "--output-dir", str(tmp_path / "dataset_run"),
              "--max-samples", "1", "--K", "0", "--Q", "0"], evaluator=tiny_evaluator)
    assert len(read_records(tmp_path / "dataset_run" / "records.jsonl")) == 1


def test_exp0_two_image_end_to_end_and_resume(tmp_path, synthetic_manifest, tiny_evaluator):
    output = tmp_path / "exp0"
    args = ["--manifest", str(synthetic_manifest), "--K", "2", "--Q", "8", "--num-vis", "1",
            "--random-trials", "2", "--output-dir", str(output), "--device", "cpu", "--no-pretrained"]
    summary = exp0_smoke_gate.main(args, evaluator=tiny_evaluator)
    rows = read_records(output / "records.jsonl")
    assert len(rows) == summary["total_records"] == 12
    assert len(list((output / "perms").glob("*.npy"))) == 12
    assert len(list((output / "visualizations").glob("*.png"))) == 1
    for row in rows:
        assert REQUIRED <= row.keys() and row["nfe_used"] <= 8
        validate_permutation(np.load(output / row["perm_path"]), 16, max_k=row["K"])
    a = [r for r in rows if r["problem"] == "A"]
    assert all(r["global_random_accuracy"] == r["object_random_accuracy"] == 1 for r in a)
    b = [r for r in rows if r["problem"] == "B"]
    assert {r["solver"] for r in b} == {"budgeted_random", "sa", "pmx_repair", "sparse_ga", "sparse_memetic_ga"}
    assert all(r["K"] is None and r["k_star"] is None for r in b)
    assert all(g["k_star"]["total_samples"] == 2 for g in summary["groups"])
    before = (output / "records.jsonl").read_bytes()
    exp0_smoke_gate.main([*args, "--resume"], evaluator=tiny_evaluator)
    assert (output / "records.jsonl").read_bytes() == before


def test_sweeps_subspaces_benchmark_and_transfer(tmp_path, synthetic_manifest, tiny_evaluator):
    common = ["--manifest", str(synthetic_manifest), "--max-samples", "1", "--device", "cpu"]
    out1 = tmp_path / "exp1"
    summary = exp1_k_sweep_and_controls.main([
        *common, "--radii", "0", "2", "--rel-rhos", "0.15", "--Q", "3", "--output-dir", str(out1)], evaluator=tiny_evaluator)
    rows = read_records(out1 / "records.jsonl")
    assert len(rows) == 3 and {r["K"] for r in rows} == {0, 1, 2}
    one = next(r for r in rows if r["K"] == 1)
    assert one["global_random_accuracy"] is None and one["hamming_dist"] == 0
    zero = next(g for g in summary["groups"] if g["K"] == 0)
    assert zero["curves"]["Worst-Case Sparse Memetic GA"]["full_denominator_accuracy"] == 1
    out2 = tmp_path / "exp2"
    exp2_subspace_locking.main([*common, "--radii", "2", "--Q", "3", "--output-dir", str(out2)], evaluator=tiny_evaluator)
    rows2 = read_records(out2 / "records.jsonl")
    assert len(rows2) == 3
    assert all(r["fg_bg_cross"] == 0 for r in rows2 if r["regime_R"] != "global")
    out3 = tmp_path / "exp3"
    args3 = [*common, "--radii", "2", "--budgets", "3", "--patch-sizes", "16", "8",
             "--solvers", "budgeted_random", "sparse_memetic_ga", "--output-dir", str(out3)]
    summary3 = exp3_solver_benchmark.main(args3, evaluator=tiny_evaluator)
    rows3 = read_records(out3 / "records.jsonl")
    assert len(rows3) == 8 and {r["patch_size"] for r in rows3} == {8, 16}
    assert len(summary3["paired_solver_tests"]) == 2
    assert all(t["paired_samples"] == 1 and t["excluded_censored_pairs"] == 1 for t in summary3["paired_solver_tests"])
    exp3_solver_benchmark.main([*args3, "--resume"], evaluator=tiny_evaluator)
    assert len(read_records(out3 / "records.jsonl")) == 8
    # A supplied saved radius-two discovery exercises actual permutation loading and diagnostic gating.
    source_rows = read_records(out1 / "records.jsonl")
    source = source_rows[1]
    source["k_star"] = 2
    np.save(out1 / source["perm_path"], cycles_to_permutation(16, [(0, 1)]))
    source_file = out1 / "transfer_source.jsonl"
    source_file.write_text(json.dumps(source) + "\n")
    out5 = tmp_path / "exp5"
    args5 = ["--source-records", str(source_file), "--target-models", "target_a", "target_b", "--paired-trials", "2",
             "--num-vis", "1", "--output-dir", str(out5)]
    summary5 = exp5_transfer_and_anatomy.main(args5, evaluator={"target_a": tiny_evaluator, "target_b": tiny_evaluator})
    rows5 = read_records(out5 / "records.jsonl")
    assert len(rows5) == 2 and len(summary5["transfer_matrix"]) == 2 and summary5["search_nfe"] == 0
    assert all(r["search_nfe"] == 0 and r["importance_nfe"] == 17 for r in rows5)
    assert all("top_importance_enrichment" in r and "paired_delta_true_prob" in r for r in rows5)
    assert len(list((out5 / "visualizations").glob("*.png"))) == 1
    exp5_transfer_and_anatomy.main([*args5, "--resume"], evaluator={"target_a": tiny_evaluator, "target_b": tiny_evaluator})
    assert len(read_records(out5 / "records.jsonl")) == 2


def test_control_summary_denominators_and_recovery():
    rows = [{"mask": True, "fooled": True}, {"mask": False, "fooled": True}, {"mask": None, "fooled": False}]
    summary = accuracy_summary(rows, "mask", rows[:2])
    assert summary["total_samples"] == 3 and summary["available_count"] == 2
    assert summary["full_denominator_accuracy"] is None
    assert summary["full_denominator_known_correct_fraction"] == pytest.approx(1 / 3)
    assert summary["full_denominator_accuracy_upper_bound"] == pytest.approx(2 / 3)
    assert summary["available_accuracy"] == summary["conditional_recovery_rate"] == .5


def test_relative_sweep_summary_pools_variable_absolute_budgets():
    from experiments.common import summarize_records
    base = dict(experiment="exp1", model="toy", problem="A", solver="sparse_memetic_ga", regime_R="global",
                Q=4, patch_size=8, seed=42, use_cache=False, radius_kind="relative", rho=.1,
                status="completed", best_margin=-1., nfe_used=4, wall_time_sec=.1,
                k_star=None, convergence_trace=[(0, -2.), (2, -1.)])
    rows = [dict(base, image_id="a", K=2, fooled=False), dict(base, image_id="b", K=4, fooled=True)]
    summary = summarize_records(rows)
    assert len(summary["groups"]) == 1
    group = summary["groups"][0]
    assert group["observed_K"] == [2, 4] and group["total_samples"] == 2
    assert group["curves"]["Worst-Case Sparse Memetic GA"]["full_denominator_accuracy"] == .5
    assert group["mean_margin_vs_nfe"][-1] == [4, -1.]
    changed = {**rows[0], "pretrained": False}
    assert len(summarize_records([*rows, changed])["groups"]) == 2


def test_resume_partial_manifest_and_torn_jsonl_no_duplicate_forwards(tmp_path, synthetic_manifest, tiny_evaluator, monkeypatch):
    output = tmp_path / "partial"
    args = ["--manifest", str(synthetic_manifest), "--output-dir", str(output), "--K", "0", "--Q", "0"]
    run.main([*args, "--max-samples", "1"], evaluator=tiny_evaluator)
    with (output / "records.jsonl").open("ab") as handle:
        handle.write(b'{"record_key":')
    run.main([*args, "--resume"], evaluator=tiny_evaluator)
    rows = read_records(output / "records.jsonl")
    assert len(rows) == 2 and len({r["record_key"] for r in rows}) == 2
    assert len((output / "records.jsonl").read_text().splitlines()) == 2

    def no_forward(*args, **kwargs):
        raise AssertionError("Completed samples must not be forwarded again")
    monkeypatch.setattr(tiny_evaluator, "get_logits", no_forward)
    run.main([*args, "--resume"], evaluator=tiny_evaluator)


def test_global_manifest_exp0_marks_object_control_unavailable(tmp_path, synthetic_dataset, tiny_evaluator):
    dataset, _ = synthetic_dataset
    manifest_path = tmp_path / "global.json"
    build_clean_manifest.main(["--dataset-path", str(dataset), "--num-samples", "1", "--output", str(manifest_path)],
                              evaluator=tiny_evaluator)
    output = tmp_path / "global_gate"
    summary = exp0_smoke_gate.main(["--manifest", str(manifest_path), "--K", "2", "--Q", "2", "--num-vis", "0",
                                   "--output-dir", str(output)], evaluator=tiny_evaluator)
    row = next(r for r in read_records(output / "records.jsonl") if r["problem"] == "A")
    assert row["object_random_accuracy"] is None and row["global_random_accuracy"] == 1
    curve = next(g for g in summary["groups"] if g["problem"] == "A")["curves"]["Object-Only Random-K"]
    assert curve["total_samples"] == 1 and curve["available_count"] == 0 and curve["available_accuracy"] is None
    with pytest.raises(ValueError, match="Foreground indices"):
        run.main(["--manifest", str(manifest_path), "--regime", "background_only", "--output-dir", str(tmp_path / "restricted")],
                 evaluator=tiny_evaluator)


def test_missing_transfer_source_fails_before_model_creation(tmp_path, monkeypatch):
    monkeypatch.setattr(exp5_transfer_and_anatomy, "get_evaluator", lambda *a, **kw: pytest.fail("Should not create a model"))
    with pytest.raises(FileNotFoundError):
        exp5_transfer_and_anatomy.main(["--source-dir", str(tmp_path / "missing"), "--output-dir", str(tmp_path / "transfer")])


@pytest.mark.parametrize("region", [np.arange(8), np.arange(8, 16)])
def test_four_panel_region_and_tight_bbox(tmp_path, tiny_evaluator, monkeypatch, region):
    from matplotlib.figure import Figure
    original_savefig = Figure.savefig
    saved = []

    def capture(fig, *args, **kwargs):
        saved.append(kwargs)
        return original_savefig(fig, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture)
    pm = PatchManager(tiny_evaluator.transform, 32, 8)
    perm = cycles_to_permutation(16, [region[:2]])
    result = save_four_panel_figure(tmp_path / "restricted.png", tiny_evaluator, pm,
                                   torch.zeros(16, 3, 8, 8), 0, perm,
                                   movable_region=region, rng=np.random.default_rng(4))
    validate_permutation(result["random_perm"], 16, region, 2)
    assert hamming_distance(result["random_perm"]) == 2
    assert saved[0]["bbox_inches"] == "tight"
    assert saved[0]["pad_inches"] == .15


@pytest.mark.parametrize("num_vis", [0, 1, 3])
def test_exp2_controls_visualizations_resume(tmp_path, synthetic_manifest, tiny_evaluator,
                                            monkeypatch, num_vis):
    from experiments import common
    from src.solvers.base import SolverResult
    calls = []

    class SuccessfulSolver:
        def solve(self, budget, problem, rng):
            moved = budget.movable_region[:2].tolist()
            perm = cycles_to_permutation(16, [moved])
            calls.append(perm)
            return SolverResult("sparse_memetic_ga", problem, perm, 1., True, 2, 2,
                                [moved], 1, 0., [(1, 1.)])

    monkeypatch.setattr(common, "build_solver", lambda *a, **kw: SuccessfulSolver())
    original_figure = exp2_subspace_locking.save_four_panel_figure
    figures = []

    def checked_figure(*args, **kwargs):
        report = original_figure(*args, **kwargs)
        validate_permutation(report["random_perm"], 16, kwargs["movable_region"], 2)
        assert hamming_distance(report["random_perm"]) == 2
        figures.append(report)
        return report

    monkeypatch.setattr(exp2_subspace_locking, "save_four_panel_figure", checked_figure)
    output = tmp_path / "exp2_controls"
    args = ["--manifest", str(synthetic_manifest), "--radii", "2", "--Q", "3",
            "--controls", "--num-vis", str(num_vis), "--output-dir", str(output)]
    summary = exp2_subspace_locking.main(args, evaluator=tiny_evaluator)
    records = read_records(output / "records.jsonl")
    assert len(records) == len(calls) == 6
    assert all(isinstance(row["same_k_mask_correct"], bool) and
               isinstance(row["same_k_drop_correct"], bool) and row["control_nfe"] == 2
               for row in records)
    paths = summary["background_only_visualizations"]
    assert len(paths) == len(figures) == min(num_vis, 2)
    assert paths == json.loads((output / "summary.json").read_text())["background_only_visualizations"]
    stamps = {p: (output / p).stat().st_mtime_ns for p in paths}
    for p in paths:
        assert p.startswith("visualizations/bg_only_k2_")
        with Image.open(output / p) as image:
            assert image.format == "PNG"
    resumed = exp2_subspace_locking.main([*args, "--resume"], evaluator=tiny_evaluator)
    assert set(resumed["background_only_visualizations"]) == set(paths)
    assert len(calls) == 6 and len(figures) == min(num_vis, 2)
    assert stamps == {p: (output / p).stat().st_mtime_ns for p in paths}
    assert read_records(output / "records.jsonl") == records
    if paths:
        (output / paths[0]).unlink()
        restored = exp2_subspace_locking.main([*args, "--resume"], evaluator=tiny_evaluator)
        assert set(restored["background_only_visualizations"]) == set(paths)
        assert (output / paths[0]).is_file() and len(calls) == 6


def test_audit_visualization_passes_region(tmp_path, synthetic_manifest, tiny_evaluator, monkeypatch):
    from experiments import common
    regions = []

    def capture(*args, **kwargs):
        regions.append(kwargs["movable_region"])

    monkeypatch.setattr(common, "save_four_panel_figure", capture)
    run.main(["--mode", "manifest", "--manifest", str(synthetic_manifest),
              "--regime", "background_only", "--K", "2", "--Q", "3", "--save-vis",
              "--output-dir", str(tmp_path / "restricted_audit")], evaluator=tiny_evaluator)
    samples = common.read_manifest(synthetic_manifest)
    assert len(regions) == len(samples)
    for region, sample in zip(regions, samples):
        assert set(region) == set(range(16)) - set(sample["fg_indices"])


def test_course_all_stages_plots_cases_and_resume(tmp_path, synthetic_manifest, tiny_evaluator, monkeypatch):
    from experiments import common, course_project_benchmark as benchmark, course_project_plots as plots
    output = tmp_path / "course"
    args = ["--stage", "all", "--manifest", str(synthetic_manifest), "--output-dir", str(output),
            "--model", "toy", "--no-pretrained", "--patch-size", "8", "--patch-sizes", "16", "8",
            "--Q", "4", "--radii", "0", "2", "4", "--random-trials", "2", "--extra-seeds", "42", "43", "43"]
    summary = benchmark.main(args, evaluator=tiny_evaluator)
    records = read_records(output / "records.jsonl")
    assert len(records) == summary["total_records"] == 68
    assert common.SOLVERS == ["budgeted_random", "sa", "pmx_repair", "sparse_ga", "sparse_memetic_ga"]
    assert {r["solver"] for r in records} == set(benchmark.COURSE_SOLVERS)
    assert all(r["nfe_used"] <= 4 and r["regime_R"] == "global" and (output / r["perm_path"]).is_file() for r in records)
    assert all(r["K"] is None for r in records if r["problem"] == "B")
    main = [r for r in records if r["experiment"] == "course_main"]
    assert len(main) == 32 and all(r["control_nfe"] == 2 for r in main)
    assert {r["solver"] for r in main if r["seed"] == 43} == {"sa", "sparse_memetic_ga"}
    scale = [r for r in records if r["experiment"] == "course_scalability"]
    assert len(scale) == 24 and {r["patch_size"] for r in scale} == {8, 16}
    assert all(r["control_nfe"] == 0 for r in scale)
    sweep = [r for r in records if r["experiment"] == "course_k_sweep"]
    assert len(sweep) == 12 and all(r["global_random_accuracy"] == 1 for r in sweep)
    stats = summary["course_stats"]
    assert len(stats["multi_seed_summary"]) == 4
    assert all(r["seeds"] == [42, 43] for r in stats["multi_seed_summary"])
    assert {r["reference"] for r in stats["problem_a_wilcoxon"]} == {"sa", "sparse_memetic_ga"}
    assert {r["scope"] for r in stats["problem_b_wilcoxon"]} == {"jointly_uncensored", "full_capped"}
    assert all(r["cap_value"] == 17 for r in stats["problem_b_wilcoxon"] if r["scope"] == "full_capped")

    def no_forward(*args, **kwargs):
        pytest.fail("Resume and record-only plotting must not forward the model")
    with monkeypatch.context() as context:
        context.setattr(tiny_evaluator, "get_logits", no_forward)
        resumed = benchmark.main([*args, "--resume"], evaluator=tiny_evaluator)
        assert resumed == summary and read_records(output / "records.jsonl") == records

    # Supply saved discoveries to exercise case ranking and real four-panel rendering;
    # this random-weight tiny model deliberately stays clean-correct during the benchmark.
    source = next(r for r in main if r["problem"] == "B")
    supplied = []
    for name, k, mask in [("large", 4, True), ("preferred", 2, True), ("fallback", 2, False)]:
        perm_path = tmp_path / f"{name}.npy"
        np.save(perm_path, cycles_to_permutation(16, [(0, 1)] + ([(2, 3)] if k == 4 else [])))
        supplied.append({**source, "record_key": name, "experiment": "case_fixture", "fooled": True,
                         "k_star": k, "same_k_mask_correct": mask, "perm_path": perm_path.name})
    source_file = tmp_path / "case_records.jsonl"
    source_file.write_text("".join(json.dumps(r) + "\n" for r in supplied))
    figures = tmp_path / "figures"
    artifacts = plots.main(["--record-dirs", str(output), "--records", str(source_file), str(output / "records.jsonl"),
                            "--output-dir", str(figures), "--patch-size", "8", "--render-cases", "1"], evaluator=tiny_evaluator)
    assert set(artifacts) == {"tables", "fig1_convergence_problem_a", "fig2_kstar_cdf_problem_b", "fig3_scalability",
                              "ppt_fig1_convergence_problem_a", "ppt_fig2_kstar_cdf_problem_b", "ppt_fig3_scalability",
                              "fig4_k_sweep", "cases", "cases_manifest"}
    assert len(artifacts["cases"]) == 1
    cases = json.loads(Path(artifacts["cases_manifest"]).read_text())
    assert cases[0]["record_key"] == "preferred" and cases[0]["k"] == 2
    assert len(cases[0]["panels"]) == 4
    for path in [artifacts[k] for k in artifacts if "fig" in k] + artifacts["cases"]:
        with Image.open(path) as image:
            assert image.format == "PNG" and image.width > 100
    table = Path(artifacts["tables"]).read_text()
    assert "Table 1" in table and "Table 2" in table and "Mean ± Std" in table
    assert "Hill Climbing" in table and "Full-Capped Wilcoxon" in table
    with monkeypatch.context() as context:
        context.setattr(plots, "get_evaluator", no_forward)
        context.setattr(tiny_evaluator, "get_logits", no_forward)
        only_records = plots.main(["--records", str(output / "records.jsonl"), "--output-dir", str(tmp_path / "record_only"),
                                  "--patch-size", "8"])
        assert "cases" not in only_records


@pytest.mark.parametrize("option", [[], ["--stage", "scalability", "--patch-sizes", "3"], ["--radii", "-2"]])
def test_course_benchmark_validation(tmp_path, synthetic_manifest, tiny_evaluator, option):
    from experiments import course_project_benchmark
    args = ["--manifest", str(synthetic_manifest), *option] if option else []
    with pytest.raises(SystemExit):
        course_project_benchmark.main(args, evaluator=tiny_evaluator)
