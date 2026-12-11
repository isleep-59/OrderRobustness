"""Offline course-project tables, convergence curves, and saved-permutation cases."""

import sys
from pathlib import Path
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
from collections import defaultdict
import re
import numpy as np
from experiments.common import (
    DEFAULTS, read_records, write_json, stable_key, get_evaluator, manager_for, load_patches, keyed_rng,
)
from experiments.course_project_benchmark import COURSE_SOLVERS, course_statistics
from src.analysis import summarize_k_star, save_four_panel_figure
from src.data import resolve_movable_region
from src.solvers.permutation_ops import hamming_distance

LABELS = dict(zip(COURSE_SOLVERS, ["Budgeted Random", "Hill Climbing", "SA", "PMX Repair GA",
                                  "Sparse GA", "Sparse Memetic GA"]))
STYLES = ["-", "--", "-.", ":", (0, (5, 1, 1, 1)), (0, (3, 1, 1, 1, 1, 1))]
PPT_SOLVERS = ["budgeted_random", "pmx_repair", "sa", "sparse_memetic_ga"]


def solver_order(rows):
    present = {r["solver"] for r in rows}
    return [s for s in COURSE_SOLVERS if s in present] + sorted(present - set(COURSE_SOLVERS))


def convergence_curves(rows):
    """Carry each incumbent forward on the query axis, retaining every image."""
    q = rows[0]["Q"]
    axis = np.array(sorted({0, q} | {int(n) for r in rows for n, _ in r["convergence_trace"] if 0 <= n <= q}))
    margins, fooled = [], []
    for row in rows:
        trace = sorted([(0, row["clean_margin"]), *row["convergence_trace"]], key=lambda point: point[0])
        times, values = np.asarray(trace).T
        positions = np.searchsorted(times, axis, side="right") - 1
        margins.append(values[positions])
        fooled.append(np.maximum.accumulate(values > 0)[positions])
    return axis, np.mean(margins, axis=0), 100 * np.mean(fooled, axis=0)


def _number(value, digits=3):
    return "—" if value is None or not np.isfinite(value) else f"{value:.{digits}f}"


def _pvalues(stats, problem, solver):
    tests = stats["problem_a_wilcoxon" if problem == "A" else "problem_b_wilcoxon"]
    return " / ".join(next((_number(t["pvalue"], 4) for t in tests if t["solver"] == solver
                           and t["reference"] == ref and (problem == "A" or t["scope"] == "full_capped")), "—")
                      for ref in ("sa", "sparse_memetic_ga"))


def comparison_table(rows, solvers):
    stats = course_statistics(rows)
    headers = ["Solver", "Problem A Mean Max Margin", "Problem A Fooling Rate (%)", "Problem A Avg Time (s)",
               "Problem A Wilcoxon p (vs SA / vs Memetic GA)", "Problem B Fooling Rate (%)",
               "Problem B Median k* (IQR)", "Problem B %(k* <= 6)", "Problem B %(k* <= 8)",
               "Problem B Avg Time (s)", "Problem B Full-Capped Wilcoxon p (vs SA / vs Memetic GA)"]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for solver in solvers:
        a, b = ([r for r in rows if r["solver"] == solver and r["problem"] == p] for p in ("A", "B"))
        def mean(group, field, scale=1):
            return _number(scale * np.mean([r[field] for r in group])) if group else "—"
        ks = summarize_k_star([r["k_star"] for r in b], [6, 8])
        quantiles = ["∞" if ks[f] is None else str(ks[f]) for f in ("median", "q25", "q75")]
        cells = [LABELS.get(solver, solver), mean(a, "best_margin"), mean(a, "fooled", 100),
                 mean(a, "wall_time_sec"), _pvalues(stats, "A", solver), mean(b, "fooled", 100),
                 f"{quantiles[0]} ({quantiles[1]}–{quantiles[2]})" if b else "—",
                 *[_number(100 * ks["cdf"][str(k)]) if b else "—" for k in (6, 8)],
                 mean(b, "wall_time_sec"), _pvalues(stats, "B", solver)]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_tables(path, rows, all_seeds, args):
    lines = [f"# Course project results: {args.model_name}, Q={args.Q}",
             f"Baseline seed {args.seed}; patch_size={args.patch_size}; Problem A K={args.K}.",
             "## Table 1: Main Solver Comparison", comparison_table(rows, solver_order(rows)),
             "k* quantiles and percentages use the full sample denominator; ∞ denotes censored quantiles. "
             "IQR is shown as the 25th–75th percentile interval. Wilcoxon tests are paired and two-sided; "
             "Problem B full-capped tests replace failures with (image_size // patch_size)² + 1.",
             "## Table 2: Operator Ablation", comparison_table(rows, [s for s in
                 ("pmx_repair", "sparse_ga", "sparse_memetic_ga", "hill_climbing", "sa") if s in solver_order(rows)])]
    multi = course_statistics(all_seeds)["multi_seed_summary"]
    if multi:
        lines.append("## Multi-seed Mean ± Std\n\nEach seed has equal weight; standard deviations use ddof=0.")
        for r in multi:
            lines.append(f"- {LABELS.get(r['solver'], r['solver'])}, Problem {r['problem']}, seeds {r['seeds']}: "
                         f"mean margin {_number(r['mean_of_mean_best_margin'])} ± {_number(r['std_of_mean_best_margin'])}; "
                         f"fooling rate {_number(100 * r['mean_fooling_rate'])} ± {_number(100 * r['std_fooling_rate'])}%; "
                         f"mean time {_number(r['mean_wall_time_sec'])} s.")
    path.write_text("\n\n".join(lines) + "\n", encoding="utf-8")


def _style(solver, solvers, *, presentation=False):
    index = COURSE_SOLVERS.index(solver) if solver in COURSE_SOLVERS else len(COURSE_SOLVERS) + solvers.index(solver)
    return {"color": f"C{index % 10}", "linestyle": STYLES[index % len(STYLES)],
            "label": LABELS.get(solver, solver), "linewidth": 2.4 if presentation else 1.8}


def _save_figure(plt, fig, axes, path, *, presentation=False):
    try:
        for ax in np.asarray(axes).flat:
            ax.grid(alpha=.22)
            ax.spines[["top", "right"]].set_visible(False)
            ax.legend(fontsize=10 if presentation else 8)
            if presentation:
                ax.xaxis.label.set_fontsize(10)
                ax.yaxis.label.set_fontsize(10)
                ax.tick_params(axis="both", labelsize=10)
        fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    finally:
        plt.close(fig)
    return str(path)


def _figure_variants(rows):
    yield "", rows
    ppt_rows = [r for r in rows if r["solver"] in PPT_SOLVERS]
    if len({r["solver"] for r in ppt_rows}) >= 2:
        yield "ppt_", ppt_rows


def _control_accuracy(rows, field):
    # Average repeated controls within image first, so images keep equal weight.
    if not rows or any(r.get(field) is None for r in rows):
        return np.nan
    images = defaultdict(list)
    for row in rows:
        images[row["image_id"]].append(row[field])
    return 100 * np.mean([np.mean(values) for values in images.values()])


def make_figures(rows, main_rows, args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output, artifacts = Path(args.output_dir), {}
    a = [r for r in main_rows if r["problem"] == "A"]
    b = [r for r in main_rows if r["problem"] == "B"]
    if a:
        for prefix, records in _figure_variants(a):
            fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
            solvers = solver_order(records)
            for solver in solvers:
                axis, margins, fooled = convergence_curves([r for r in records if r["solver"] == solver])
                for ax, values in zip(axes, (margins, fooled)):
                    ax.plot(axis, values, drawstyle="steps-post", **_style(solver, solvers, presentation=bool(prefix)))
            for ax in axes:
                ax.set(xlabel="Model Queries", xlim=(0, max(1, args.Q)))
            axes[0].axhline(0.0, color="#666666", linestyle=":", linewidth=1.0, zorder=1)
            axes[0].set(ylabel="Mean Best Error Margin (> 0 = Misclassified)")
            axes[1].set(ylabel="Images Fooled (%)", ylim=(0, 100))
            name = f"{prefix}fig1_convergence_problem_a"
            artifacts[name] = _save_figure(plt, fig, axes, output / f"{name}.png", presentation=bool(prefix))
    if b:
        for prefix, records in _figure_variants(b):
            fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
            radii, solvers = list(range(2, 33, 2)), solver_order(records)
            for solver in solvers:
                ks = summarize_k_star([r["k_star"] for r in records if r["solver"] == solver], radii)
                ax.plot(radii, [100 * ks["cdf"][str(k)] for k in radii],
                        **_style(solver, solvers, presentation=bool(prefix)))
            ax.set(xlabel="Allowed Displaced Patches k", ylabel="Images Fooled Using ≤ k Patches (%)",
                   xlim=(2, 32), ylim=(0, 100), xticks=radii)
            name = f"{prefix}fig2_kstar_cdf_problem_b"
            artifacts[name] = _save_figure(plt, fig, [ax], output / f"{name}.png", presentation=bool(prefix))
    scale = [r for r in rows if r["problem"] == "A" and r["K"] == args.K and r["seed"] == args.seed]
    if any(r["experiment"] == "course_scalability" for r in scale):
        scale = [r for r in scale if r["experiment"] == "course_scalability"]
    if len({r["patch_size"] for r in scale}) >= 2:
        groups = defaultdict(list)
        for row in scale:
            groups[(row["image_size"] // row["patch_size"]) ** 2].append(row)
        sizes = sorted(groups)
        xpos = np.arange(len(sizes))
        ticklabels = [f"N={n}\n({int(round(n**0.5))}×{int(round(n**0.5))})" for n in sizes]
        for prefix, records in _figure_variants(scale):
            fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), layout="constrained")
            solvers = solver_order(records)
            for solver in solvers:
                series = [[r for r in groups[n] if r["solver"] == solver] for n in sizes]
                for ax, field, factor in zip(axes, ("best_margin", "fooled", "wall_time_sec"), (1, 100, 1)):
                    values = [factor * np.mean([r[field] for r in group]) if group else np.nan for group in series]
                    ax.plot(xpos, values, marker="o", **_style(solver, solvers, presentation=bool(prefix)))
            for ax in axes:
                ax.set(xlabel="Grid Scale N", xticks=xpos, xticklabels=ticklabels)
            axes[0].axhline(0.0, color="#666666", linestyle=":", linewidth=1.0)
            axes[0].set(ylabel="Mean Max Error Margin")
            axes[1].set(ylabel="Images Fooled (%)", ylim=(0, 100))
            axes[2].set(ylabel="Avg Time per Image (s)")
            name = f"{prefix}fig3_scalability"
            artifacts[name] = _save_figure(plt, fig, axes, output / f"{name}.png", presentation=bool(prefix))
    sweep = [r for r in rows if r["problem"] == "A" and r["seed"] == args.seed and r["patch_size"] == args.patch_size
             and (r["experiment"] == "course_k_sweep" or "global_random_accuracy" in r)]
    if any(r["experiment"] == "course_k_sweep" for r in sweep):
        sweep = [r for r in sweep if r["experiment"] == "course_k_sweep"]
    if sweep and (any(r["experiment"] == "course_k_sweep" for r in sweep) or len({r["K"] for r in sweep}) >= 2):
        fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
        radii, solvers = sorted({r["K"] for r in sweep}), solver_order(sweep)
        xpos = np.arange(len(radii))
        for field, label, color, style in (("global_random_accuracy", "Average-Case Random-K", "black", ":"),
                                           ("same_k_mask_correct", "Same-K Patch Masking", "gray", "--")):
            ax.plot(xpos, [_control_accuracy([r for r in sweep if r["K"] == k], field) for k in radii],
                    label=label, color=color, linestyle=style, marker="o")
        for solver in solvers:
            values = []
            for k in radii:
                group = [r for r in sweep if r["K"] == k and r["solver"] == solver]
                values.append(100 * np.mean([not r["fooled"] for r in group]) if group else np.nan)
            ax.plot(xpos, values, marker="o", **_style(solver, solvers))
        ax.set(xlabel="Max Displaced Patches K", ylabel="Classification Accuracy (%)", ylim=(0, 102),
               xticks=xpos, xticklabels=[str(k) for k in radii])
        fig.supxlabel("Controls averaged within image across searches; masking uses each search's displaced patches.", fontsize=8)
        name = "fig4_k_sweep"
        artifacts[name] = _save_figure(plt, fig, [ax], output / f"{name}.png")
    return artifacts


def render_cases(rows, args, evaluator):
    def priority(row):
        k = row.get("k_star")
        preferred = row["problem"] == "B" and k is not None and np.isfinite(k) and k >= 2 and row.get("same_k_mask_correct") is True
        main_solver = row.get("solver") in ("sa", "sparse_memetic_ga")
        clean_margin = float(row.get("clean_margin", 0.0))
        return (not preferred, k if preferred else np.inf, not main_solver, clean_margin, row["image_id"], row["solver"])

    ranked = sorted([r for r in rows if r["fooled"] and r.get("perm_path")], key=priority)
    selected, repeated, seen_images = [], [], set()
    for row in ranked:
        if row["image_id"] in seen_images:
            repeated.append(row)
        else:
            selected.append(row)
            seen_images.add(row["image_id"])
    selected = (selected + repeated)[:args.render_cases]
    reports = []
    model = get_evaluator({**DEFAULTS, **vars(args)}, evaluator) if selected else None
    for index, row in enumerate(selected):
        manager = manager_for(model, row)
        patches = load_patches(row, manager, model)
        perm_path = Path(row["_record_dir"]) / row["perm_path"]
        perm = np.load(perm_path, allow_pickle=False)
        k = hamming_distance(perm)
        stem = re.sub(r"[^A-Za-z0-9_.-]", "_", Path(row["image_path"]).stem)
        path = Path(args.output_dir) / "cases" / f"case_{index}_{stem}_k{k}.png"
        region = resolve_movable_region(manager.num_patches, row.get("regime_R", "global"), row.get("fg_indices"))
        report = save_four_panel_figure(path, model, manager, patches, row["true_label"], perm,
                                       rng=keyed_rng(row["seed"], row["record_key"], "course_case"), movable_region=region)
        reports.append({**report, "record_key": row["record_key"], "image_id": row["image_id"],
                        "problem": row["problem"], "solver": row["solver"], "perm_path": str(perm_path)})
    manifest = Path(args.output_dir) / "cases" / "cases_manifest.json"
    write_json(manifest, reports)
    return {"cases": [r["output_path"] for r in reports], "cases_manifest": str(manifest)}


def main(argv=None, *, evaluator=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record-dirs", nargs="+", default=[])
    parser.add_argument("--records", nargs="+", default=[])
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", "--baseline-seed", type=int, default=42)
    parser.add_argument("--patch-size", type=int, default=16)
    parser.add_argument("--K", type=int, default=8)
    parser.add_argument("--Q", type=int)
    parser.add_argument("--render-cases", type=int, default=0)
    parser.add_argument("--model", dest="model_name")
    parser.add_argument("--device")
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=None)
    args = parser.parse_args(argv)
    if not args.record_dirs and not args.records:
        parser.error("Provide --record-dirs or --records")
    if args.render_cases < 0 or args.patch_size <= 0 or args.K < 0 or (args.Q is not None and args.Q < 0):
        parser.error("Require render-cases, K, Q >= 0 and patch-size > 0")
    records = {}
    for path in [*(Path(d) / "records.jsonl" for d in args.record_dirs), *map(Path, args.records)]:
        if not path.is_file():
            raise FileNotFoundError(path)
        for row in read_records(path):
            if row["status"] == "completed":
                records.setdefault(row.get("record_key", stable_key(row)), {**row, "_record_dir": str(path.resolve().parent)})
    rows = list(records.values())
    for field, option in (("model", "model_name"), ("Q", "Q")):
        value = getattr(args, option)
        if value is not None:
            rows = [r for r in rows if r[field] == value]
        values = {r[field] for r in rows}
        if len(values) != 1:
            parser.error(f"Select one {field} with --{field}; found {len(values)} completed groups")
        setattr(args, option, values.pop())
    if args.pretrained is None:
        args.pretrained = rows[0].get("pretrained", True)
    main_rows = [r for r in rows if r["patch_size"] == args.patch_size and (r["problem"] == "B" or r["K"] == args.K)]
    if any(r["experiment"] == "course_main" for r in main_rows):
        main_rows = [r for r in main_rows if r["experiment"] == "course_main"]
    elif len({r["experiment"] for r in main_rows}) > 1:
        parser.error("Main comparison requires records from one experiment")
    baseline = [r for r in main_rows if r["seed"] == args.seed]
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    args.output_dir = str(output)
    table = output / "tables.md"
    write_tables(table, baseline, main_rows, args)
    artifacts = {"tables": str(table), **make_figures(rows, baseline, args)}
    if args.render_cases:
        artifacts.update(render_cases(rows, args, evaluator))
    return artifacts


if __name__ == "__main__":
    main()
