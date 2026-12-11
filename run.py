"""Audit clean-correct images in single-image, manifest, or ImageFolder mode."""

from pathlib import Path
from experiments.common import (
    common_parser, settings_from_args, get_evaluator, scan_dataset, read_manifest,
    RecordStore, audit_sample, save_summary,
)
from src.data import get_label_from_path


def main(argv=None, *, evaluator=None, config=None):
    parser = common_parser(__doc__)
    parser.add_argument("--mode", choices=("single", "manifest", "dataset"))
    parser.add_argument("--image-path")
    parser.add_argument("--true-label", type=int)
    parser.add_argument("--dataset-path")
    parser.add_argument("--solver")
    parser.add_argument("--problem", choices=("A", "B"))
    parser.add_argument("--K", type=int)
    parser.add_argument("--Q", type=int)
    parser.add_argument("--regime", choices=("global", "background_only", "object_only"))
    parser.add_argument("--save-perms", action="store_true")
    parser.add_argument("--save-vis", action="store_true")
    settings = settings_from_args(parser, argv, config)
    mode = settings.get("mode", "manifest" if settings.get("manifest") else "single")
    if mode == "single":
        if not settings.get("image_path"):
            parser.error("--image-path is required in single mode")
        path = Path(settings["image_path"]).resolve()
        label = settings.get("true_label")
        if label is None:
            label = get_label_from_path(path)
        if label is None:
            parser.error("Cannot infer true label; pass --true-label")
        samples = [{"image_id": path.stem, "image_path": str(path), "true_label": label,
                    "synset": path.parent.name}]
    elif mode == "manifest":
        if not settings.get("manifest"):
            parser.error("--manifest is required in manifest mode")
        samples = read_manifest(settings["manifest"])
    else:
        samples = list(scan_dataset(settings["dataset_path"]))
    if settings["max_samples"] is not None:
        samples = samples[:settings["max_samples"]]
    store = RecordStore(settings["output_dir"], settings["resume"])
    model = get_evaluator(settings, evaluator)
    for sample in samples:
        audit_sample(store, sample, settings, model, controls=True,
                     save_perms=settings["save_perms"], save_vis=settings["save_vis"])
    return save_summary(store)


if __name__ == "__main__":
    main()
