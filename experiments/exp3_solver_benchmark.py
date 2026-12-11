"""Full factorial solver, query budget, and audit grid benchmark for A and B."""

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
    parser.add_argument("--solvers", nargs="+")
    parser.add_argument("--radii", nargs="+", type=int)
    parser.add_argument("--budgets", nargs="+", type=int)
    parser.add_argument("--patch-sizes", nargs="+", type=int)
    settings = settings_from_args(parser, argv, config, solvers=SOLVERS, radii=[6, 8, 12],
                                  budgets=[500, 1000, 2000, 5000], patch_sizes=[32, 16, 8])
    if not settings.get("manifest"):
        parser.error("--manifest is required")
    if any(k < 0 for k in settings["radii"]) or any(q < 0 for q in settings["budgets"]):
        parser.error("Radii and budgets must be nonnegative")
    store = RecordStore(settings["output_dir"], settings["resume"])
    model = get_evaluator(settings, evaluator)
    if any(p <= 0 or model.image_size % p for p in settings["patch_sizes"]):
        parser.error("Every patch size must divide the input image size")
    samples = read_manifest(settings["manifest"], settings["max_samples"])
    for patch_size in settings["patch_sizes"]:
        for q in settings["budgets"]:
            for sample in samples:
                for solver in settings["solvers"]:
                    for problem, k in [("A", k) for k in settings["radii"]] + [("B", settings["K"])]:
                        audit_sample(store, sample, {**settings, "patch_size": patch_size, "Q": q,
                                     "solver": solver, "problem": problem, "K": k, "regime": "global"},
                                     model, experiment="exp3", save_perms=True,
                                     extra={"benchmark": "full_factorial"})
    return save_summary(store, paired_solver_tests=paired_solver_tests(store.records),
                        design="All solvers x budgets x audit patch sizes; A at each radius and B over the full grid.")


if __name__ == "__main__":
    main()
