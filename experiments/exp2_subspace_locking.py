"""Separate background, object, and full-grid permutation subspaces."""

import sys
import numpy as np
from pathlib import Path
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.common import (
    common_parser, settings_from_args, get_evaluator, manager_for, read_manifest,
    sample_geometry, RecordStore, audit_sample, audit_key, save_summary, load_patches, keyed_rng,
)
from src.analysis import save_four_panel_figure
from src.data import resolve_movable_region


def main(argv=None, *, evaluator=None, config=None):
    parser = common_parser(__doc__)
    parser.add_argument("--radii", nargs="+", type=int)
    parser.add_argument("--Q", type=int)
    parser.add_argument("--min-fg-ratio", type=float)
    parser.add_argument("--max-fg-ratio", type=float)
    parser.add_argument("--controls", action="store_true")
    parser.add_argument("--num-vis", type=int)
    settings = settings_from_args(parser, argv, config, radii=[4, 8, 16], min_fg_ratio=.20,
                                  max_fg_ratio=.70, controls=False, num_vis=3)
    if not settings.get("manifest"):
        parser.error("--manifest is required")
    if not 0 <= settings["min_fg_ratio"] <= settings["max_fg_ratio"] <= 1 or any(k < 0 for k in settings["radii"]):
        parser.error("Require 0 <= min-fg-ratio <= max-fg-ratio <= 1 and nonnegative radii")
    store = RecordStore(settings["output_dir"], settings["resume"])
    model = get_evaluator(settings, evaluator)
    manager = manager_for(model, settings)
    visualizations = sorted(path.relative_to(store.directory).as_posix()
                            for path in (store.directory / "visualizations").glob("bg_only_*.png")
                            if path.is_file())
    resumed_records = {rec["record_key"]: rec for rec in store.records}
    excluded, eligible = 0, 0
    for sample in read_manifest(settings["manifest"], settings["max_samples"]):
        sample = sample_geometry(sample, model, manager, settings["bbox_dir"])
        ratio = sample["bbox_patch_ratio"]
        if ratio is None or not settings["min_fg_ratio"] <= ratio <= settings["max_fg_ratio"]:
            excluded += 1
            continue
        eligible += 1
        for regime in ("background_only", "object_only", "global"):
            for k in settings["radii"]:
                audit_settings = {**settings, "regime": regime, "K": k, "problem": "A",
                                  "solver": "sparse_memetic_ga"}
                rec = audit_sample(store, sample, audit_settings, model, experiment="exp2",
                                   save_perms=True, controls=bool(settings.get("controls", False)))
                if rec is None:
                    rec = resumed_records.get(audit_key(sample, audit_settings, model, manager, "exp2"))
                if (regime == "background_only" and rec is not None
                        and rec["status"] == "completed" and rec["fooled"]
                        and len(visualizations) < settings["num_vis"] and rec.get("perm_path")):
                    path = store.directory / "visualizations" / f"bg_only_k{k}_{Path(sample['image_id']).stem}.png"
                    if path.exists():
                        continue
                    region = resolve_movable_region(manager.num_patches, regime, sample["fg_indices"])
                    perm = np.load(store.directory / rec["perm_path"], allow_pickle=False)
                    patches = load_patches(sample, manager, model)
                    save_four_panel_figure(path, model, manager, patches, sample["true_label"], perm,
                                          movable_region=region,
                                          rng=keyed_rng(settings["seed"], rec["record_key"], "visualization"))
                    visualizations.append(path.relative_to(store.directory).as_posix())
    return save_summary(store, eligible_samples=eligible, excluded_bbox_samples=excluded,
                        background_only_visualizations=visualizations)


if __name__ == "__main__":
    main()
