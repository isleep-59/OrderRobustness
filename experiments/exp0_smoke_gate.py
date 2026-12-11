"""Stage 0: fixed-radius controls and five-solver minimum-radius pilot."""

import sys
from pathlib import Path
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.common import (
    common_parser, settings_from_args, get_evaluator, read_manifest, RecordStore,
    audit_sample, save_summary, paired_solver_tests, SOLVERS,
)


def main(argv=None, *, evaluator=None, config=None):
    parser = common_parser(__doc__)
    parser.add_argument("--K", type=int)
    parser.add_argument("--Q", type=int)
    parser.add_argument("--num-vis", type=int)
    parser.add_argument("--random-trials", type=int)
    settings = settings_from_args(parser, argv, config)
    if not settings.get("manifest"):
        parser.error("--manifest is required")
    store = RecordStore(settings["output_dir"], settings["resume"])
    model = get_evaluator(settings, evaluator)
    samples = read_manifest(settings["manifest"], settings["max_samples"])
    for index, sample in enumerate(samples):
        audit_sample(store, sample, {**settings, "problem": "A", "regime": "global", "solver": "sparse_memetic_ga"},
                     model, experiment="exp0", controls=True, random_controls=True,
                     save_perms=True, save_vis=index < settings["num_vis"])
        for solver in SOLVERS:
            audit_sample(store, sample, {**settings, "problem": "B", "regime": "global", "solver": solver},
                         model, experiment="exp0", save_perms=True)
    return save_summary(store, paired_solver_tests=paired_solver_tests(store.records),
                        gate="Pilot measurements only; inspect accuracy gaps and diagnostic images before a larger run.")


if __name__ == "__main__":
    main()
