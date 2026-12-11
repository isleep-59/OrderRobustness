"""Build a deterministic, class-balanced intersection of clean-correct images."""

import sys
from pathlib import Path
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from collections import defaultdict, deque
import numpy as np
from experiments.common import (
    common_parser, settings_from_args, get_evaluator, manager_for, scan_dataset,
    sample_geometry, load_patches, RecordStore, stable_key, write_json, crop_pct_for,
)


def balanced_order(samples, seed):
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for sample in samples:
        groups[sample["true_label"]].append(sample)
    classes = sorted(groups)
    rng.shuffle(classes)
    for label in classes:
        rng.shuffle(groups[label])
    return {label: deque(groups[label]) for label in classes}


def main(argv=None, *, evaluator=None, config=None):
    parser = common_parser(__doc__, manifest=False)
    parser.add_argument("--dataset-path")
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--min-fg-ratio", type=float)
    parser.add_argument("--output", "--output-path", dest="output")
    settings = settings_from_args(parser, argv, config, num_samples=200, min_fg_ratio=.20)
    if settings["num_samples"] < 0 or not 0 <= settings["min_fg_ratio"] <= 1:
        parser.error("Require num_samples >= 0 and min-fg-ratio in [0, 1]")
    names = settings.get("models", [settings["model_name"]])
    models = {name: get_evaluator(settings, evaluator, name) for name in names}
    managers = {name: manager_for(model, settings) for name, model in models.items()}
    reference = names[0]
    output = Path(settings.get("output", Path(settings["output_dir"]) / "manifest.json")).resolve()
    if output.exists() and not settings["resume"]:
        raise FileExistsError(f"{output} exists; use --resume or a new output path")
    store = RecordStore(output.parent / (output.stem + ".screening"), settings["resume"])
    cached = {r["record_key"]: r for r in store.records}
    groups = balanced_order(scan_dataset(settings["dataset_path"]), settings["seed"])
    signature = {"models": names, "pretrained": settings["pretrained"], "seed": settings["seed"],
                 "bbox_dir": settings["bbox_dir"], "min_fg_ratio": settings["min_fg_ratio"],
                 "transforms": {name: repr(model.transform) for name, model in models.items()},
                 "patch_sizes": {name: manager.patch_size for name, manager in managers.items()}}
    selected, examined = [], 0
    # Each round accepts at most one image per class. Rejections do not consume
    # a class's turn; exhausted classes drop out. This balances accepted images.
    active = list(groups)
    while active and len(selected) < settings["num_samples"]:
        remaining = []
        for label in active:
            queue = groups[label]
            while queue:
                if settings["max_samples"] is not None and examined >= settings["max_samples"]:
                    queue.clear()
                    break
                sample = queue.popleft()
                examined += 1
                key = stable_key({"sample": sample, "signature": signature})
                row = cached.get(key)
                if row is None:
                    sample = sample_geometry(sample, models[reference], managers[reference], settings["bbox_dir"])
                    accepted = not settings["bbox_dir"] or (
                        sample["bbox_available"] and sample["bbox_patch_ratio"] >= settings["min_fg_ratio"])
                    predictions = {}
                    if accepted:
                        for name in names:
                            manager, model = managers[name], models[name]
                            patches = load_patches(sample, manager, model)
                            image = manager.reconstruct_from_patches(patches, np.arange(manager.num_patches))
                            pred = int(model.get_logits(image).argmax(-1).item())
                            predictions[name] = pred
                            accepted = accepted and pred == sample["true_label"]
                    row = {"record_key": key, "sample": sample, "accepted": bool(accepted),
                           "clean_predictions": predictions}
                    store.append(row)
                    cached[key] = row
                if row["accepted"]:
                    selected.append({**row["sample"], "clean_predictions": row["clean_predictions"]})
                    break
            if queue:
                remaining.append(label)
            if len(selected) >= settings["num_samples"]:
                break
        active = remaining
    manager = managers[reference]
    meta = {**signature, "dataset_path": str(Path(settings["dataset_path"]).resolve()),
            "image_size": manager.image_size, "patch_size": manager.patch_size,
            "num_samples": len(selected), "requested_samples": settings["num_samples"],
            "examined_samples": examined, "sampling": "seeded round-robin over accepted classes",
            "bbox_required": bool(settings["bbox_dir"])}
    if settings["bbox_dir"]:
        meta["crop_pct"] = crop_pct_for(models[reference])
    manifest = {"meta": meta, "samples": selected}
    write_json(output, manifest)
    return manifest


if __name__ == "__main__":
    main()
