"""Reuse saved permutations for cross-model transfer and occlusion anatomy."""

import sys
from pathlib import Path
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from collections import defaultdict
import numpy as np
from experiments.common import (
    common_parser, settings_from_args, get_evaluator, manager_for, read_records,
    read_manifest, sample_geometry, load_patches, RecordStore, keyed_rng, stable_key, write_json,
)
from src.analysis import (
    evaluate_transfer_pair, analyze_spatial_mechanisms, paired_wilcoxon, save_four_panel_figure,
)
from src.data import resolve_movable_region
from src.solvers.permutation_ops import validate_permutation, cycles_to_permutation, hamming_distance


def source_permutation(row, records_path, perm_dir=None):
    if row.get("perm_path"):
        path = Path(row["perm_path"])
        if perm_dir:
            path = Path(perm_dir) / path.name
        elif not path.is_absolute():
            path = records_path.parent / path
        return np.load(path, allow_pickle=False)
    if row.get("best_perm") is not None:
        return np.asarray(row["best_perm"])
    if "displaced_cycles" in row and row.get("image_size") and row.get("patch_size"):
        n = (row["image_size"] // row["patch_size"]) ** 2
        return cycles_to_permutation(n, row["displaced_cycles"])
    raise ValueError(f"No saved permutation for {row.get('image_id')}")


def transfer_summary(rows):
    fields = ("source_model", "target_model", "source_solver", "source_problem", "K", "Q",
              "patch_size", "regime_R", "seed", "source_seed", "source_use_cache", "paired_trials",
              "source_experiment", "source_radius_kind", "source_rho", "source_pretrained",
              "target_pretrained", "source_solver_config_key")
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row.get(f) for f in fields)].append(row)
    matrix = []
    for key, group in groups.items():
        clean = [r for r in group if r["clean_correct"]]
        cell = {**dict(zip(fields, key)), "total_samples": len(group), "clean_correct_samples": len(clean),
                "clean_incorrect_samples": len(group) - len(clean),
                "transfer_fooled_rate_all": float(np.mean([r["transfer_fooled"] for r in group])),
                "transfer_fooling_rate": float(np.mean([r["transfer_fooled"] for r in clean])) if clean else None,
                "paired_random_fooled_rate": float(np.mean([r["paired_random_fooled_rate"] for r in clean])) if clean else None,
                "mean_delta_true_prob": float(np.mean([r["delta_true_prob"] for r in clean])) if clean else None,
                "mean_paired_delta_true_prob": float(np.mean([r["paired_delta_true_prob"] for r in clean])) if clean else None,
                "wilcoxon_delta_true_prob": paired_wilcoxon([r["delta_true_prob"] for r in clean],
                                                            [r["paired_delta_true_prob"] for r in clean]),
                "wilcoxon_fooled": paired_wilcoxon([float(r["transfer_fooled"]) for r in clean],
                                                   [r["paired_random_fooled_rate"] for r in clean])}
        for field in ("mean_jump_dist", "max_jump_dist", "top_importance_hit_fraction", "top_importance_enrichment", "fg_bg_cross"):
            values = [r[field] for r in group if field in r]
            cell[f"mean_{field}"] = float(np.mean(values)) if values else None
        matrix.append(cell)
    return {"total_records": len(rows), "transfer_matrix": matrix,
            "search_nfe": 0, "delta_convention": "clean true-class probability minus perturbed true-class probability",
            "denominator": "Transfer fooling and paired tests use target-clean-correct samples; all-sample errors are reported separately.",
            "importance": "clean true-class logit minus single-patch-masked true-class logit"}


def main(argv=None, *, evaluator=None, config=None):
    parser = common_parser(__doc__)
    parser.add_argument("--source-dir")
    parser.add_argument("--source-records", "--records", nargs="+", dest="source_records")
    parser.add_argument("--perm-dir")
    parser.add_argument("--target-models", nargs="+")
    parser.add_argument("--paired-trials", type=int)
    parser.add_argument("--num-vis", type=int)
    settings = settings_from_args(parser, argv, config, paired_trials=10)
    paths = settings.get("source_records", [])
    if settings.get("source_dir"):
        paths = [*paths, str(Path(settings["source_dir"]) / "records.jsonl")]
    if not paths or settings["paired_trials"] <= 0:
        parser.error("Provide --source-dir or --source-records, and positive --paired-trials")
    supplements = {s["image_id"]: s for s in read_manifest(settings["manifest"])} if settings.get("manifest") else {}
    sources, seen, sample_ids = [], set(), set()
    for value in paths:
        path = Path(value).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Source records do not exist: {path}")
        for row in read_records(path):
            if row.get("status", "completed") != "completed":
                continue
            row = {**supplements.get(row["image_id"], {}), **row}
            identity = (str(path), row.get("record_key", stable_key(row)))
            if identity in seen:
                continue
            seen.add(identity)
            if (settings["max_samples"] is not None and row["image_id"] not in sample_ids
                    and len(sample_ids) >= settings["max_samples"]):
                continue
            sample_ids.add(row["image_id"])
            image_path = Path(row["image_path"])
            if not image_path.is_absolute():
                row["image_path"] = str((path.parent / image_path).resolve())
            sources.append((row, path))
    store = RecordStore(settings["output_dir"], settings["resume"])
    num_vis = sum("visualization_path" in r for r in store.records)
    for name in settings.get("target_models", [settings["model_name"]]):
        model = get_evaluator(settings, evaluator, name)
        importance_cache = {}
        for source, path in sources:
            if source.get("image_size", model.image_size) != model.image_size:
                raise ValueError("Transfer requires a matching source and target input resolution")
            target_settings = {**settings, "patch_size": source.get("patch_size", model.patch_size)}
            manager = manager_for(model, target_settings)
            perm = source_permutation(source, path, settings.get("perm_dir"))
            region = resolve_movable_region(manager.num_patches, source.get("regime_R", "global"), source.get("fg_indices"))
            perm = validate_permutation(perm, manager.num_patches, region)
            sample = sample_geometry(source, model, manager, settings["bbox_dir"])
            key = stable_key({"source": source, "perm": perm, "target": name,
                              "target_transform": repr(model.transform), "pretrained": settings["pretrained"],
                              "seed": settings["seed"], "paired_trials": settings["paired_trials"]})
            if key in store.completed:
                continue
            patches = load_patches(sample, manager, model)
            result = evaluate_transfer_pair(model, manager, patches, sample["true_label"], perm,
                                            region, settings["paired_trials"], keyed_rng(settings["seed"], key))
            importance_key = (sample["image_path"], sample["true_label"], manager.patch_size)
            if importance_key not in importance_cache:
                importance_cache[importance_key] = model.compute_patch_occlusion_importance(patches, manager, sample["true_label"])
                importance_nfe = manager.num_patches + 1
            else:
                importance_nfe = 0
            row = {"record_key": key, "image_id": source["image_id"], "image_path": sample["image_path"],
                   "true_label": sample["true_label"], "source_record_key": source.get("record_key"),
                   "source_model": source["model"], "target_model": name,
                   "source_solver": source.get("solver"), "source_problem": source.get("problem"),
                   "source_experiment": source.get("experiment"), "source_radius_kind": source.get("radius_kind"),
                   "source_rho": source.get("rho"), "source_pretrained": source.get("pretrained"),
                   "target_pretrained": settings["pretrained"],
                   "source_solver_config_key": stable_key(source.get("solver_kwargs", {})),
                   "source_seed": source.get("seed"), "source_use_cache": source.get("use_cache"),
                   "K": source.get("K"), "Q": source.get("Q"), "regime_R": source.get("regime_R", "global"),
                   "patch_size": manager.patch_size, "seed": settings["seed"], "k_star": source.get("k_star"),
                   "hamming_dist": hamming_distance(perm),
                   "paired_trials": settings["paired_trials"], "search_nfe": 0,
                   "transfer_control_nfe": settings["paired_trials"] + 2, "importance_nfe": importance_nfe,
                   **result, **analyze_spatial_mechanisms(perm, manager.num_patches_per_dim,
                        importance_cache[importance_key], sample["fg_indices"])}
            if (source.get("k_star") in (2, 4, 6) and hamming_distance(perm) == source["k_star"]
                    and num_vis < settings["num_vis"]):
                vis = store.directory / "visualizations" / f"{key}.png"
                save_four_panel_figure(vis, model, manager, patches, sample["true_label"], perm,
                                      rng=keyed_rng(settings["seed"], key, "visualization"))
                row["visualization_path"] = vis.relative_to(store.directory).as_posix()
                num_vis += 1
            store.append(row)
    summary = transfer_summary(store.records)
    write_json(store.directory / "summary.json", summary)
    return summary


if __name__ == "__main__":
    main()
