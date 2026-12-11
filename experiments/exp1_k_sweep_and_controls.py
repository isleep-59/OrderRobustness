"""Five-curve absolute and optional foreground-relative radius sweeps."""

import sys
from pathlib import Path
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import math
from experiments.common import (
    common_parser, settings_from_args, get_evaluator, read_manifest, RecordStore,
    audit_sample, save_summary, sample_geometry, manager_for,
)


def main(argv=None, *, evaluator=None, config=None):
    parser = common_parser(__doc__)
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--radii", nargs="+", type=int)
    parser.add_argument("--rel-rhos", nargs="+", type=float)
    parser.add_argument("--Q", type=int)
    parser.add_argument("--random-trials", type=int)
    settings = settings_from_args(parser, argv, config, radii=[0, 2, 4, 6, 8, 12, 16, 24, 32], rel_rhos=[])
    if not settings.get("manifest"):
        parser.error("--manifest is required")
    if any(k < 0 for k in settings["radii"]) or any(not 0 <= rho <= 1 for rho in settings["rel_rhos"]):
        parser.error("Require radii >= 0 and rel-rhos in [0, 1]")
    store = RecordStore(settings["output_dir"], settings["resume"])
    samples = read_manifest(settings["manifest"], settings["max_samples"])
    for name in settings.get("models", [settings["model_name"]]):
        model = get_evaluator(settings, evaluator, name)
        manager = manager_for(model, settings)
        for sample in samples:
            sample = sample_geometry(sample, model, manager, settings["bbox_dir"])
            radii = [(k, {"radius_kind": "absolute", "rho": None}) for k in settings["radii"]]
            if sample["fg_indices"] is not None:
                radii += [(math.floor(rho * len(sample["fg_indices"])),
                           {"radius_kind": "relative", "rho": rho}) for rho in settings["rel_rhos"]]
            for k, extra in radii:
                audit_sample(store, sample, {**settings, "model_name": name, "K": k,
                             "problem": "A", "regime": "global", "solver": "sparse_memetic_ga"}, model,
                             experiment="exp1", controls=True, random_controls=True, save_perms=True, extra=extra)
    return save_summary(store)


if __name__ == "__main__":
    main()
