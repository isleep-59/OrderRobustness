"""Shared CLI, sample geometry, durable records, and experiment summaries."""

import argparse
from collections import defaultdict
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from src.analysis import (
    analyze_spatial_mechanisms, evaluate_same_k_controls, save_four_panel_figure,
    summarize_k_star, paired_wilcoxon,
)
from src.data import (
    PatchManager, BBox, get_label_from_path, parse_ilsvrc_xml,
    project_bboxes_to_eval_crop, bboxes_to_patch_masks, resolve_movable_region,
)
from src.models import ModelEvaluator, QueryBudgetEvaluator
from src.solvers import build_solver, run_random_k_trials
from src.solvers.permutation_ops import validate_permutation
from src.utils import append_jsonl, load_completed_keys, load_yaml_config, seed_everything

DEFAULTS = dict(model_name="deit_tiny_patch16_224", pretrained=True, eval_batch_size=64,
                K=8, Q=2000, problem="A", regime="global", solver="sparse_memetic_ga",
                seed=42, device=None, max_samples=None, resume=False, use_cache=False,
                use_compile=False, include_misclassified=False, bbox_dir=None,
                dataset_path="./datasets/imagenet/imagenet_1k/val", output_base_dir="./results",
                save_perms=False, save_vis=False, random_trials=5, num_vis=3)
SOLVERS = ["budgeted_random", "sa", "pmx_repair", "sparse_ga", "sparse_memetic_ga"]


def common_parser(description, *, manifest=True):
    parser = argparse.ArgumentParser(description=description, argument_default=argparse.SUPPRESS)
    parser.add_argument("--config")
    parser.add_argument("--device")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output-dir")
    parser.add_argument("--model", dest="model_name")
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction)
    parser.add_argument("--eval-batch-size", type=int)
    parser.add_argument("--image-size", type=int)
    parser.add_argument("--patch-size", type=int)
    parser.add_argument("--use-compile", action="store_true")
    parser.add_argument("--use-cache", action="store_true")
    parser.add_argument("--bbox-dir")
    parser.add_argument("--include-misclassified", action="store_true")
    if manifest:
        parser.add_argument("--manifest")
    return parser


def read_config(path, seen=()):
    path = Path(path).resolve()
    if path in seen:
        raise ValueError("Cyclic YAML inheritance")
    config = load_yaml_config(path)
    if not isinstance(config, dict):
        raise ValueError("Config must be a YAML mapping")
    parent = config.pop("extends", None)
    return {**(read_config(path.parent / parent, (*seen, path)) if parent else {}), **config}


def settings_from_args(parser, argv=None, config=None, **defaults):
    args = vars(parser.parse_args(argv))
    yaml_config = read_config(args["config"]) if args.get("config") else {}
    settings = {**DEFAULTS, **defaults, **yaml_config, **(config or {}), **args}
    settings.setdefault("output_dir", settings["output_base_dir"])
    for name in ("K", "Q", "max_samples", "num_vis"):
        value = settings.get(name)
        if value is not None and (not isinstance(value, int) or value < 0):
            parser.error(f"{name} must be a nonnegative integer")
    if settings["eval_batch_size"] <= 0 or settings["random_trials"] <= 0:
        parser.error("batch size and random trials must be positive")
    seed_everything(settings["seed"])
    return settings


def get_evaluator(settings, evaluator=None, model_name=None):
    name = model_name or settings["model_name"]
    if isinstance(evaluator, dict):
        if name not in evaluator:
            raise ValueError(f"No injected evaluator for {name}")
        return evaluator[name]
    if evaluator is not None:
        return evaluator
    options = {key: settings[key] for key in
               ("pretrained", "device", "eval_batch_size", "use_compile", "image_size", "patch_size")
               if key in settings}
    return ModelEvaluator(model_name=name, **options)


def manager_for(evaluator, settings):
    if settings.get("image_size", evaluator.image_size) != evaluator.image_size:
        raise ValueError("Injected evaluator image_size does not match configuration")
    return PatchManager(evaluator.transform, evaluator.image_size,
                        settings.get("patch_size", evaluator.patch_size))


def crop_pct_for(evaluator):
    """Infer the actual Resize/CenterCrop geometry, rather than guessing crop_pct."""
    from torchvision.transforms import Resize, CenterCrop
    transforms = getattr(evaluator.transform, "transforms", [])
    resize = next((t for t in transforms if isinstance(t, Resize)), None)
    crop = next((t for t in transforms if isinstance(t, CenterCrop)), None)
    if resize is None or crop is None or not isinstance(resize.size, int):
        raise ValueError("BBox projection requires Resize(shorter side) then CenterCrop")
    crop_size = crop.size if isinstance(crop.size, (tuple, list)) else (crop.size, crop.size)
    if tuple(crop_size) != (evaluator.image_size, evaluator.image_size):
        raise ValueError("Unexpected center crop size")
    # Small upward offset avoids floor(image_size/crop_pct) rounding below resize.size.
    return evaluator.image_size / (resize.size + 1e-9)


def scan_dataset(dataset_path):
    root = Path(dataset_path).resolve()
    if not root.is_dir():
        raise ValueError(f"Dataset directory does not exist: {root}")
    for path in sorted(root.glob("*/*")):
        if path.is_file() and path.suffix.lower() in {".jpeg", ".jpg", ".png"}:
            label = get_label_from_path(path)
            if label is not None:
                yield {"image_id": path.relative_to(root).as_posix(), "image_path": str(path),
                       "synset": path.parent.name, "true_label": label}


def read_manifest(path, max_samples=None):
    path = Path(path).resolve()
    data = json.loads(path.read_text(encoding="utf-8"))
    samples, meta = (data["samples"], data.get("meta", {})) if isinstance(data, dict) else (data, {})
    result = []
    for original in samples:
        sample = dict(original)
        for field in ("image_path", "bbox_path"):
            if sample.get(field):
                file = Path(sample[field])
                sample[field] = str((path.parent / file).resolve() if not file.is_absolute() else file)
        sample.setdefault("image_id", Path(sample["image_path"]).stem)
        sample.setdefault("synset", Path(sample["image_path"]).parent.name)
        for field in ("image_size", "patch_size", "crop_pct"):
            if field in meta:
                sample.setdefault(field, meta[field])
        result.append(sample)
    if len({s["image_id"] for s in result}) != len(result):
        raise ValueError("Manifest image_id values must be unique")
    return result if max_samples is None else result[:max_samples]


def sample_geometry(sample, evaluator, manager, bbox_dir=None):
    """Reproject XML at each audit scale; never reuse wrong-grid foreground IDs."""
    sample = dict(sample)
    xml = Path(bbox_dir) / (Path(sample["image_path"]).stem + ".xml") if bbox_dir else None
    if xml is None and sample.get("bbox_path"):
        xml = Path(sample["bbox_path"])
    boxes = None
    if xml is not None and xml.is_file():
        size, original_boxes = parse_ilsvrc_xml(xml)
        pct = crop_pct_for(evaluator)
        boxes = project_bboxes_to_eval_crop(original_boxes, size, manager.image_size, pct)
        sample.update(bbox_path=str(xml.resolve()), crop_pct=pct)
    elif sample.get("projected_bboxes") is not None:
        same_crop = sample.get("image_size", manager.image_size) == manager.image_size
        if sample.get("crop_pct") is not None:
            same_crop = same_crop and np.isclose(sample["crop_pct"], crop_pct_for(evaluator))
        if same_crop:
            boxes = [BBox(**b) for b in sample["projected_bboxes"]]
        else:
            raise ValueError("BBox crop changed; provide source XML to reproject annotations")
    if boxes is not None:
        masks = bboxes_to_patch_masks(boxes, manager.image_size, manager.patch_size)
        sample.update(fg_indices=masks["foreground"].tolist(), bbox_patch_ratio=masks["fg_ratio"],
                      projected_bboxes=[asdict(b) for b in boxes], bbox_available=True)
    else:
        matches = (sample.get("image_size", manager.image_size) == manager.image_size
                   and sample.get("patch_size", manager.patch_size) == manager.patch_size)
        foreground = sample.get("fg_indices") if matches else None
        if foreground is not None:
            foreground = resolve_movable_region(manager.num_patches, "object_only", foreground)
            sample.update(fg_indices=foreground.tolist(), bbox_available=True,
                          bbox_patch_ratio=len(foreground) / manager.num_patches)
        else:
            sample.update(fg_indices=None, bbox_available=False, bbox_patch_ratio=None)
    ratio = sample["bbox_patch_ratio"]
    sample["size_bucket"] = None if ratio is None else ("small" if ratio < .2 else "medium" if ratio <= .5 else "large")
    sample.update(image_size=manager.image_size, patch_size=manager.patch_size)
    return sample


def load_patches(sample, manager, evaluator):
    with Image.open(sample["image_path"]) as image:
        return manager.image_to_patches(image).to(evaluator.device)


def json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def stable_key(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=json_value,
                                     allow_nan=False).encode()).hexdigest()[:24]


def keyed_rng(seed, key, namespace="search"):
    digest = hashlib.sha256(f"{seed}:{key}:{namespace}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:16], "little"))


def write_json(path, value):
    path = Path(path)
    encoded = json.dumps(value, indent=2, default=json_value, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(encoded, encoding="utf-8")
    temporary.replace(path)


def read_records(path):
    path = Path(path)
    if not path.exists():
        return []
    lines = path.read_bytes().splitlines()
    records = []
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except (ValueError, UnicodeDecodeError):
            if index != len(lines) - 1:
                raise ValueError(f"Corrupt interior JSONL record in {path}") from None
    return records


class RecordStore:
    """Single writer: artifacts first, then one fsynced JSONL completion record."""
    def __init__(self, output_dir, resume=False):
        self.directory = Path(output_dir).resolve()
        self.path = self.directory / "records.jsonl"
        if self.path.exists() and self.path.stat().st_size and not resume:
            raise FileExistsError(f"{self.path} exists; use --resume or a new output directory")
        self.completed = {key[0] for key in load_completed_keys(self.path, ["record_key"])}
        self.records = read_records(self.path)

    def append(self, record):
        if record["record_key"] in self.completed:
            return
        append_jsonl(self.path, record)
        self.completed.add(record["record_key"])
        self.records.append(record)

    def save_perm(self, key, perm, suffix=""):
        path = self.directory / "perms" / f"{key}{suffix}.npy"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, perm, allow_pickle=False)
        return path.relative_to(self.directory).as_posix()


def audit_key(sample, settings, evaluator, manager, experiment, extra=None):
    semantics = {name: settings.get(name) for name in
                 ("model_name", "pretrained", "K", "Q", "problem", "regime", "solver", "seed",
                  "use_cache", "solver_kwargs", "include_misclassified", "random_trials")}
    if settings["problem"] == "B":
        semantics["K"] = None  # Problem B searches the full movable region.
    return stable_key({"experiment": experiment, "sample": sample, "settings": semantics,
                       "transform": repr(evaluator.transform), "image_size": manager.image_size,
                       "patch_size": manager.patch_size, "extra": extra})


def audit_sample(store, sample, settings, evaluator, *, experiment="run", controls=False,
                 random_controls=False, save_perms=False, save_vis=False, extra=None):
    manager = manager_for(evaluator, settings)
    sample = sample_geometry(sample, evaluator, manager, settings.get("bbox_dir"))
    key = audit_key(sample, settings, evaluator, manager, experiment, extra)
    if key in store.completed:
        return None
    patches = load_patches(sample, manager, evaluator)
    region = resolve_movable_region(manager.num_patches, settings["regime"], sample["fg_indices"])
    cap = settings["K"] if settings["problem"] == "A" else None
    budget = QueryBudgetEvaluator(evaluator, manager, patches, sample["true_label"], settings["Q"],
                                  region, cap, settings["use_cache"])
    clean = budget.evaluate_clean()
    record = {**sample, "record_key": key, "experiment": experiment,
              "model": settings["model_name"], "pretrained": settings["pretrained"],
              "regime_R": settings["regime"], "K": cap, "Q": settings["Q"],
              "problem": settings["problem"], "solver": settings["solver"],
              "seed": settings["seed"], "use_cache": settings["use_cache"],
              "include_misclassified": settings["include_misclassified"],
              "random_trials": settings["random_trials"],
              "eval_batch_size": evaluator.eval_batch_size, "device": str(evaluator.device),
              "solver_kwargs": settings.get("solver_kwargs", {}),
              "clean_margin": clean["clean_margin"], "clean_correct": clean["clean_correct"],
              "best_margin": None, "fooled": None, "hamming_dist": None,
              "same_k_mask_correct": None, "same_k_drop_correct": None, "k_star": None,
              "nfe_used": 0, "wall_time_sec": budget.wall_time_sec, "displaced_cycles": [],
              "status": "completed", **(extra or {})}
    if not clean["clean_correct"] and not settings["include_misclassified"]:
        record["status"] = "skipped_clean_misclassified"
        store.append(record)
        return record
    solver = build_solver(settings["solver"], **settings.get("solver_kwargs", {}))
    result = solver.solve(budget, settings["problem"], keyed_rng(settings["seed"], key))
    validate_permutation(result.best_perm, manager.num_patches, region, cap)
    if result.nfe_used > settings["Q"]:
        raise AssertionError("Solver exceeded query budget")
    result_fields = asdict(result)
    result_fields.pop("best_perm")
    record.update(result_fields)
    record["control_nfe"] = 0
    if controls:
        record.update(evaluate_same_k_controls(evaluator, manager, patches, sample["true_label"], result.best_perm))
        record["control_nfe"] += 1 + int(record["same_k_drop_correct"] is not None)
    if random_controls:
        for name, movable in (("global_random", np.arange(manager.num_patches)),
                              ("object_random", sample["fg_indices"])):
            k = settings["K"]
            record[f"{name}_accuracy"] = None
            if k == 1 or movable is None or len(movable) < k:
                record[f"{name}_unavailable_reason"] = "exact radius 1 is impossible" if k == 1 else "insufficient foreground/grid patches"
                continue
            trials = run_random_k_trials(evaluator, manager, patches, sample["true_label"], k,
                                         num_trials=settings["random_trials"], movable_region=movable,
                                         rng=keyed_rng(settings["seed"], key, name))
            record[f"{name}_accuracy"] = trials["accuracy"]
            record[f"{name}_mean_margin"] = float(trials["margins"].mean())
            record[f"{name}_trials"] = trials["n_trials"]
            record["control_nfe"] += trials["n_forwards"]
    record.update(analyze_spatial_mechanisms(result.best_perm, manager.num_patches_per_dim,
                                            fg_indices=sample["fg_indices"]))
    if save_perms:
        record["perm_path"] = store.save_perm(key, result.best_perm)
    if save_vis:
        path = store.directory / "visualizations" / f"{key}.png"
        save_four_panel_figure(path, evaluator, manager, patches, sample["true_label"], result.best_perm,
                              rng=keyed_rng(settings["seed"], key, "visualization"), movable_region=region)
        record["visualization_path"] = path.relative_to(store.directory).as_posix()
    store.append(record)
    return record


def accuracy_summary(rows, field, fooled_rows=None):
    """Keep M visible and report bounds, rather than impute unavailable controls."""
    values = [r[field] for r in rows if r.get(field) is not None]
    fooled_rows = [] if fooled_rows is None else fooled_rows
    recovered = [r[field] for r in fooled_rows if r.get(field) is not None]
    return {"total_samples": len(rows), "available_count": len(values),
            "unavailable_count": len(rows) - len(values), "correct_sum": float(sum(values)),
            "full_denominator_accuracy": float(sum(values) / len(rows)) if rows and len(values) == len(rows) else None,
            "full_denominator_known_correct_fraction": float(sum(values) / len(rows)) if rows else None,
            "full_denominator_accuracy_upper_bound": float((sum(values) + len(rows) - len(values)) / len(rows)) if rows else None,
            "available_accuracy": float(np.mean(values)) if values else None,
            "fooled_samples": len(fooled_rows), "fooled_available_count": len(recovered),
            "conditional_recovery_rate": float(np.mean(recovered)) if recovered and len(recovered) == len(fooled_rows) else None,
            "available_conditional_recovery_rate": float(np.mean(recovered)) if recovered else None}


def summarize_records(records):
    fields = ("experiment", "model", "problem", "solver", "regime_R", "K", "Q", "patch_size",
              "seed", "use_cache", "radius_kind", "rho", "benchmark", "image_size",
              "pretrained", "include_misclassified", "random_trials", "solver_config_key")
    groups = defaultdict(list)
    for record in records:
        # A relative-budget curve is indexed by rho, even when foreground sizes
        # give different absolute K values on different images.
        values = tuple(stable_key(record.get("solver_kwargs", {})) if f == "solver_config_key"
                       else None if f == "K" and record.get("radius_kind") == "relative"
                       else record.get(f) for f in fields)
        groups[values].append(record)
    result = []
    for key, all_rows in groups.items():
        rows = [dict(r, searched_correct=not r["fooled"]) for r in all_rows if r["status"] == "completed"]
        fooled = [r for r in rows if r["fooled"]]
        group = {**dict(zip(fields, key)), "input_samples": len(all_rows), "total_samples": len(rows),
                 "solver_kwargs": all_rows[0].get("solver_kwargs", {}),
                 "observed_K": sorted({r["K"] for r in rows if r["K"] is not None}),
                 "skipped_clean_misclassified": len(all_rows) - len(rows),
                 "mean_best_margin": float(np.mean([r["best_margin"] for r in rows])) if rows else None,
                 "mean_nfe": float(np.mean([r["nfe_used"] for r in rows])) if rows else None,
                 "mean_wall_time_sec": float(np.mean([r["wall_time_sec"] for r in rows])) if rows else None,
                 "k_star": summarize_k_star([r["k_star"] for r in rows]),
                 "curves": {name: accuracy_summary(rows, field, fooled) for name, field in (
                     ("Global Random-K", "global_random_accuracy"), ("Object-Only Random-K", "object_random_accuracy"),
                     ("Same-K Patch Masking", "same_k_mask_correct"), ("Same-K Token Drop", "same_k_drop_correct"),
                     ("Worst-Case Sparse Memetic GA" if key[3] == "sparse_memetic_ga" else "Worst-Case Search", "searched_correct"))}}
        cross = [r["fg_bg_cross"] for r in rows if "fg_bg_cross" in r]
        group["mean_fg_bg_cross"] = float(np.mean(cross)) if cross else None
        # Carry-forward incumbent traces at a common NFE axis, not generation indices.
        axis = sorted({int(point[0]) for r in rows for point in r.get("convergence_trace", [])}
                      | {r["nfe_used"] for r in rows} | {r["Q"] for r in rows})
        group["mean_margin_vs_nfe"] = [
            [q, float(np.mean([next(m for n, m in reversed(r["convergence_trace"]) if n <= q) for r in rows]))]
            for q in axis]
        result.append(group)
    return {"total_records": len(records), "groups": result,
            "rate_convention": "Full denominator is all audited samples in a group. If any controls are unavailable the full accuracy is null; report known-correct lower and possible upper bounds plus available-only accuracy.",
            "recovery_convention": "Correct control outcomes conditional on all searched-fooled samples; null if any needed control is unavailable. Available-only recovery is separately labeled."}


def save_summary(store, **extra):
    summary = {**summarize_records(store.records), **extra}
    write_json(store.directory / "summary.json", summary)
    return summary


def paired_solver_tests(records, reference="sparse_memetic_ga"):
    """No finite surrogate for censoring: test jointly observed pairs, label selection."""
    groups = defaultdict(dict)
    for row in records:
        if row["problem"] == "B" and row["status"] == "completed":
            context = tuple(row.get(k) for k in ("model", "Q", "patch_size", "regime_R", "seed", "use_cache",
                                                 "image_size", "pretrained", "include_misclassified"))
            groups[context].setdefault(row["solver"], {})[row["image_id"]] = row["k_star"]
    tests = []
    for context, solvers in groups.items():
        ref = solvers.get(reference, {})
        for solver, values in solvers.items():
            if solver == reference:
                continue
            ids = sorted(ref.keys() & values.keys())
            observed = [i for i in ids if ref[i] is not None and values[i] is not None]
            tests.append({"model": context[0], "Q": context[1], "patch_size": context[2],
                          "regime_R": context[3], "seed": context[4], "use_cache": context[5],
                          "image_size": context[6], "pretrained": context[7], "include_misclassified": context[8],
                          "solver": solver, "reference": reference,
                          "paired_samples": len(ids), "jointly_uncensored_pairs": len(observed),
                          "excluded_censored_pairs": len(ids) - len(observed),
                          "scope": "conditional on both solvers finding a finite k_star; use full-denominator CDF for overall comparison",
                          **paired_wilcoxon([values[i] for i in observed], [ref[i] for i in observed])})
    return tests
