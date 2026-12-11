"""Course-project solver comparison, audit-grid scaling, and radius sweep."""

import sys
from pathlib import Path
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from collections import defaultdict
import numpy as np
from experiments.common import (
    common_parser, settings_from_args, get_evaluator, read_manifest, RecordStore,
    audit_sample, save_summary, paired_wilcoxon,
)

COURSE_SOLVERS = ["budgeted_random", "hill_climbing", "sa", "pmx_repair", "sparse_ga", "sparse_memetic_ga"]
REFERENCES = ("sparse_memetic_ga", "sa")


def _paired_result(values, reference):
    return {"paired_samples": len(values),
            "mean_diff": float(np.mean(np.subtract(values, reference))) if values else None,
            **paired_wilcoxon(values, reference)}


def course_statistics(records):
    """Pair by image, retain censored samples, and weight distinct seeds equally.

    Differences are solver minus reference; seed standard deviations use ddof=0.
    """
    result = {"problem_a_wilcoxon": [], "problem_b_wilcoxon": [], "multi_seed_summary": []}
    completed = [r for r in records if r["status"] == "completed"]
    for problem in ("A", "B"):
        fields = ("experiment", "model", *(("K",) if problem == "A" else ()), "Q", "patch_size", "seed")
        groups = defaultdict(lambda: defaultdict(dict))
        for row in completed:
            if row["problem"] == problem:
                groups[tuple(row[f] for f in fields)][row["solver"]][row["image_id"]] = row
        for key, solvers in groups.items():
            for reference in REFERENCES:
                if reference not in solvers:
                    continue
                ref = solvers[reference]
                for solver, values in solvers.items():
                    if solver == reference:
                        continue
                    ids = sorted(values.keys() & ref.keys())
                    base = {**dict(zip(fields, key)), "reference": reference, "solver": solver}
                    if problem == "A":
                        result["problem_a_wilcoxon"].append({**base, **_paired_result(
                            [values[i]["best_margin"] for i in ids], [ref[i]["best_margin"] for i in ids])})
                        continue
                    caps = {(r["image_size"] // r["patch_size"]) ** 2 + 1
                            for rows in (values, ref) for r in rows.values()}
                    if len(caps) != 1:
                        raise ValueError("Problem B comparison requires matching image geometry")
                    cap = caps.pop()
                    observed = [i for i in ids if all(r[i]["k_star"] is not None and
                                np.isfinite(r[i]["k_star"]) for r in (values, ref))]
                    for scope, selected in (("jointly_uncensored", observed), ("full_capped", ids)):
                        arrays = [[cap if rows[i]["k_star"] is None or not np.isfinite(rows[i]["k_star"])
                                   else rows[i]["k_star"] for i in selected] for rows in (values, ref)]
                        result["problem_b_wilcoxon"].append({
                            **base, "scope": scope, "total_paired_samples": len(ids),
                            **({"cap_value": cap} if scope == "full_capped" else {}),
                            **_paired_result(*arrays)})
    fields = ("experiment", "model", "problem", "solver", "K", "Q", "patch_size")
    groups = defaultdict(lambda: defaultdict(list))
    for row in completed:
        groups[tuple(row[f] for f in fields)][row["seed"]].append(row)
    for key, seeds in groups.items():
        if len(seeds) < 2:
            continue
        margins = [np.mean([r["best_margin"] for r in rows]) for rows in seeds.values()]
        rates = [np.mean([r["fooled"] for r in rows]) for rows in seeds.values()]
        times = [np.mean([r["wall_time_sec"] for r in rows]) for rows in seeds.values()]
        result["multi_seed_summary"].append({
            **dict(zip(fields, key)), "seeds": sorted(seeds),
            "mean_of_mean_best_margin": float(np.mean(margins)), "std_of_mean_best_margin": float(np.std(margins)),
            "mean_fooling_rate": float(np.mean(rates)), "std_fooling_rate": float(np.std(rates)),
            "mean_wall_time_sec": float(np.mean(times))})
    return result


def main(argv=None, *, evaluator=None, config=None):
    parser = common_parser(__doc__)
    parser.add_argument("--stage", choices=("main", "scalability", "k_sweep", "all"))
    parser.add_argument("--solvers", nargs="+", choices=COURSE_SOLVERS)
    parser.add_argument("--problems", nargs="+", choices=("A", "B"))
    parser.add_argument("--K", type=int)
    parser.add_argument("--Q", type=int)
    parser.add_argument("--extra-seeds", nargs="*", type=int)
    parser.add_argument("--multi-seed-solvers", nargs="+", choices=COURSE_SOLVERS)
    parser.add_argument("--patch-sizes", nargs="+", type=int)
    parser.add_argument("--radii", nargs="+", type=int)
    parser.add_argument("--k-sweep-solvers", nargs="+", choices=COURSE_SOLVERS)
    parser.add_argument("--random-trials", type=int)
    settings = settings_from_args(
        parser, argv, config, stage="main", solvers=COURSE_SOLVERS, problems=["A", "B"], K=8, Q=2000,
        extra_seeds=[], multi_seed_solvers=["sa", "sparse_memetic_ga"], patch_sizes=[32, 16, 8],
        radii=[0, 2, 4, 8, 16, 32], k_sweep_solvers=["sa", "sparse_memetic_ga"], random_trials=5)
    if not settings.get("manifest"):
        parser.error("--manifest is required")
    if any(k < 0 for k in settings["radii"]):
        parser.error("Radii must be nonnegative")
    stages = ("main", "scalability", "k_sweep") if settings["stage"] == "all" else (settings["stage"],)
    model = get_evaluator(settings, evaluator)
    if "scalability" in stages and any(p <= 0 or model.image_size % p for p in settings["patch_sizes"]):
        parser.error("Every patch size must divide the input image size")
    samples = read_manifest(settings["manifest"], settings["max_samples"])
    store = RecordStore(settings["output_dir"], settings["resume"])
    settings = {**settings, "regime": "global"}
    for stage in stages:
        if stage == "main":
            for seed in [settings["seed"], *[s for s in settings["extra_seeds"] if s != settings["seed"]]]:
                for sample in samples:
                    for solver in settings["solvers"]:
                        if seed != settings["seed"] and solver not in settings["multi_seed_solvers"]:
                            continue
                        for problem in settings["problems"]:
                            audit_sample(store, sample, {**settings, "seed": seed, "solver": solver,
                                         "problem": problem, "K": settings["K"] if problem == "A" else None},
                                         model, controls=True, save_perms=True, experiment="course_main")
        elif stage == "scalability":
            for patch_size in settings["patch_sizes"]:
                for sample in samples:
                    for solver in settings["solvers"]:
                        audit_sample(store, sample, {**settings, "patch_size": patch_size,
                                     "solver": solver, "problem": "A"}, model,
                                     controls=False, save_perms=True, experiment="course_scalability")
        else:
            for k in settings["radii"]:
                for sample in samples:
                    for solver in settings["k_sweep_solvers"]:
                        audit_sample(store, sample, {**settings, "K": k, "solver": solver, "problem": "A"},
                                     model, controls=True, random_controls=True, save_perms=True,
                                     experiment="course_k_sweep")
    return save_summary(store, course_stats=course_statistics(store.records))


if __name__ == "__main__":
    main()
