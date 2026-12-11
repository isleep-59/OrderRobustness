"""Numerical and CLI contracts for the offline course-project reports."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from experiments import course_project_benchmark as benchmark, course_project_plots as plots
from src.analysis import paired_wilcoxon


def record(solver="sa", image_id="a", **kwargs):
    return dict(dict(experiment="course_main", model="toy", problem="A", solver=solver, image_id=image_id,
                     image_size=64, patch_size=16, K=8, Q=8, seed=42, status="completed", best_margin=-1.,
                     clean_margin=-2., fooled=False, k_star=None, wall_time_sec=1.,
                     convergence_trace=[(0, -2.), (2, -1.)]), **kwargs)


def test_problem_a_pairing_references_and_contexts():
    records = [record(solver, str(i), best_margin=m) for solver, margins in
               (("sa", [1, -2, 0, 4]), ("sparse_memetic_ga", [2, -1, 0, 5]), ("hill_climbing", [0, -4, 0, 2]))
               for i, m in enumerate(margins)]
    records += [record("hill_climbing", "unpaired", best_margin=100),
                record("sa", "skipped", best_margin=None, status="skipped_clean_misclassified")]
    # Each context differs in exactly one required grouping field.
    for field, value in (("experiment", "other"), ("model", "other"), ("K", 4), ("Q", 12),
                         ("patch_size", 8), ("seed", 43)):
        records.extend(record(s, **{field: value}, best_margin=10) for s in ("sa", "sparse_memetic_ga"))
    stats = benchmark.course_statistics(records)["problem_a_wilcoxon"]
    assert len(stats) == 16 and all(t["solver"] != t["reference"] for t in stats)
    test = next(t for t in stats if t["solver"] == "hill_climbing" and t["reference"] == "sparse_memetic_ga")
    assert test["paired_samples"] == 4 and test["mean_diff"] == -2
    assert test["median_diff"] == -2.5 and test["n_nonzero"] == 3
    expected = paired_wilcoxon([0, -4, 0, 2], [2, -1, 0, 5])
    assert {k: test[k] for k in expected} == expected


def test_problem_b_jointly_observed_and_full_capped():
    records = [record(solver, str(i), problem="B", K=None, k_star=k) for solver, values in
               (("sa", [4, 6, None, None]), ("sparse_memetic_ga", [2, None, 4, None])) for i, k in enumerate(values)]
    records.append(record("sa", "unpaired", problem="B", K=None, k_star=2))
    stats = benchmark.course_statistics(records)["problem_b_wilcoxon"]
    assert len(stats) == 4
    observed = next(t for t in stats if t["solver"] == "sa" and t["scope"] == "jointly_uncensored")
    assert observed["paired_samples"] == 1 and observed["total_paired_samples"] == 4
    assert observed["mean_diff"] == observed["median_diff"] == 2
    full = next(t for t in stats if t["solver"] == "sa" and t["scope"] == "full_capped")
    assert full["cap_value"] == 17 and full["paired_samples"] == 4
    assert full["mean_diff"] == 1 and full["n_nonzero"] == 3
    expected = paired_wilcoxon([4, 6, 17, 17], [2, 17, 4, 17])
    assert {k: full[k] for k in expected} == expected
    for row in records:
        row["k_star"] = None
    censored = benchmark.course_statistics(records)["problem_b_wilcoxon"]
    assert all(t["paired_samples"] == 0 and t["pvalue"] is None for t in censored if t["scope"] == "jointly_uncensored")
    assert all(t["pvalue"] == 1 and t["n_nonzero"] == 0 for t in censored if t["scope"] == "full_capped")
    records[0]["image_size"] = 32
    with pytest.raises(ValueError, match="geometry"):
        benchmark.course_statistics(records)


def test_distinct_seed_summary_weights_seeds_equally():
    records = [record(image_id="a", best_margin=1, wall_time_sec=1),
               record(image_id="b", best_margin=3, wall_time_sec=3, fooled=True),
               record(seed=43, best_margin=9, wall_time_sec=6, fooled=True),
               record(seed=44, status="skipped_clean_misclassified"), record("hill_climbing")]
    multi = benchmark.course_statistics(records)["multi_seed_summary"]
    assert len(multi) == 1
    assert multi[0]["seeds"] == [42, 43]
    assert multi[0]["mean_of_mean_best_margin"] == 5.5 and multi[0]["std_of_mean_best_margin"] == 3.5
    assert multi[0]["mean_fooling_rate"] == .75 and multi[0]["std_fooling_rate"] == .25
    assert multi[0]["mean_wall_time_sec"] == 4


def test_convergence_uses_queries_carry_forward_and_strict_crossing():
    rows = [record(convergence_trace=[(0, -2), (2, 0), (5, 2)]),
            record(image_id="b", clean_margin=-4, convergence_trace=[(0, -4), (3, -1)])]
    axis, margins, fooled = plots.convergence_curves(rows)
    np.testing.assert_array_equal(axis, [0, 2, 3, 5, 8])
    np.testing.assert_array_equal(margins, [-3, -2, -.5, .5, .5])
    np.testing.assert_array_equal(fooled, [0, 0, 0, 50, 50])


def test_controls_average_within_images_and_preserve_missing():
    rows = [record(global_random_accuracy=0), record("sparse_ga", global_random_accuracy=1),
            record(image_id="b", global_random_accuracy=1)]
    assert plots._control_accuracy(rows, "global_random_accuracy") == 75
    assert np.isnan(plots._control_accuracy(rows, "same_k_mask_correct"))
    assert np.isnan(plots._control_accuracy([], "global_random_accuracy"))


@pytest.fixture
def captured_figures(monkeypatch):
    from matplotlib.figure import Figure
    captures = {}
    def capture(fig, path, **kwargs):
        captures[path.stem] = fig
    monkeypatch.setattr(Figure, "savefig", capture)
    return captures


def test_plot_data_cdf_scalability_and_sweep_fallback(tmp_path, captured_figures):
    args = argparse.Namespace(output_dir=str(tmp_path), K=8, Q=8, patch_size=16, seed=42)
    rows = [record(problem="B", K=None, k_star=2), record(image_id="b", problem="B", K=None),
            record(image_size=224, patch_size=32, best_margin=3),
            record(image_size=224, patch_size=16, best_margin=4, fooled=True, wall_time_sec=2),
            record(image_size=224, patch_size=8, best_margin=5, fooled=True, wall_time_sec=4)]
    radii = [0, 2, 4, 8, 12, 16, 24, 32]
    rows.extend(record(K=k, image_size=224, global_random_accuracy=1 - k / 40, same_k_mask_correct=True)
                for k in radii)
    artifacts = plots.make_figures(rows, rows[:3], args)
    assert set(artifacts) == {"fig1_convergence_problem_a", "fig2_kstar_cdf_problem_b",
                              "fig3_scalability", "fig4_k_sweep"}
    convergence = captured_figures["fig1_convergence_problem_a"].axes
    assert [ax.get_xlabel() for ax in convergence] == ["Model Queries"] * 2
    assert convergence[0].get_ylabel() == "Mean Best Error Margin (> 0 = Misclassified)"
    assert convergence[1].get_ylabel() == "Images Fooled (%)"
    assert convergence[1].get_ylim() == (0, 100)
    assert convergence[0].lines[-1].get_zorder() == 1
    cdf = captured_figures["fig2_kstar_cdf_problem_b"].axes[0]
    np.testing.assert_array_equal(cdf.lines[0].get_xdata(), np.arange(2, 33, 2))
    np.testing.assert_array_equal(cdf.lines[0].get_ydata(), np.full(16, 50))
    assert cdf.get_xlabel() == "Allowed Displaced Patches k"
    assert cdf.get_ylabel() == "Images Fooled Using ≤ k Patches (%)"
    assert cdf.get_xlim() == (2, 32) and cdf.get_ylim() == (0, 100)
    scale_figure = captured_figures["fig3_scalability"]
    np.testing.assert_array_equal(scale_figure.get_size_inches(), [15, 4.2])
    scale = scale_figure.axes
    assert len(scale) == 3
    assert [ax.get_ylabel() for ax in scale] == ["Mean Max Error Margin", "Images Fooled (%)", "Avg Time per Image (s)"]
    for ax in scale:
        np.testing.assert_array_equal(ax.lines[0].get_xdata(), [0, 1, 2])
        np.testing.assert_array_equal(ax.get_xticks(), [0, 1, 2])
        assert [t.get_text() for t in ax.get_xticklabels()] == ["N=49\n(7×7)", "N=196\n(14×14)", "N=784\n(28×28)"]
        assert ax.get_xlabel() == "Grid Scale N"
    np.testing.assert_array_equal(scale[0].lines[0].get_ydata(), [3, 1.5, 5])
    np.testing.assert_array_equal(scale[1].lines[0].get_ydata(), [0, 50, 100])
    np.testing.assert_array_equal(scale[2].lines[0].get_ydata(), [1, 1.5, 4])
    assert scale[1].get_ylim() == (0, 100)
    for ax in (convergence[0], scale[0]):
        reference = ax.lines[-1]
        np.testing.assert_array_equal(reference.get_ydata(), [0, 0])
        assert reference.get_color() == "#666666" and reference.get_linestyle() == ":"
        assert reference.get_linewidth() == 1
        assert reference.get_label() not in ax.get_legend_handles_labels()[1]
    sweep = captured_figures["fig4_k_sweep"].axes[0]
    for line in sweep.lines:
        np.testing.assert_array_equal(line.get_xdata(), np.arange(len(radii)))
    np.testing.assert_array_equal(sweep.get_xticks(), np.arange(len(radii)))
    assert [t.get_text() for t in sweep.get_xticklabels()] == [str(k) for k in radii]
    assert sweep.get_xlabel() == "Max Displaced Patches K"
    assert sweep.get_ylabel() == "Classification Accuracy (%)" and sweep.get_ylim() == (0, 102)
    np.testing.assert_allclose(sweep.lines[0].get_ydata(), [100 * (1 - k / 40) for k in radii])
    assert [line.get_label() for line in sweep.lines[:2]] == ["Average-Case Random-K", "Same-K Patch Masking"]
    assert set(plots.make_figures(rows[:1], rows[:1], args)) == {"fig2_kstar_cdf_problem_b"}


def test_ppt_figures_keep_four_core_solvers_and_report_data(tmp_path, captured_figures):
    args = argparse.Namespace(output_dir=str(tmp_path), K=8, Q=8, patch_size=16, seed=42)
    main = [record(solver, problem=problem, k_star=2 if problem == "B" else None)
            for solver in benchmark.COURSE_SOLVERS for problem in ("A", "B")]
    scale = [record(solver, experiment="course_scalability", patch_size=patch_size)
             for solver in benchmark.COURSE_SOLVERS for patch_size in (8, 16, 32)
             if not (solver == "sa" and patch_size == 16)]
    artifacts = plots.make_figures(main + scale, main, args)
    names = {"fig1_convergence_problem_a", "fig2_kstar_cdf_problem_b", "fig3_scalability"}
    assert set(artifacts) == names | {f"ppt_{name}" for name in names}
    assert all(Path(path) == tmp_path / f"{name}.png" for name, path in artifacts.items())
    for name in names:
        report, presentation = captured_figures[name], captured_figures[f"ppt_{name}"]
        assert len(report.axes) == len(presentation.axes)
        for report_ax, ppt_ax in zip(report.axes, presentation.axes):
            report_lines = dict(zip(report_ax.get_legend_handles_labels()[1], report_ax.get_legend_handles_labels()[0]))
            ppt_lines = dict(zip(ppt_ax.get_legend_handles_labels()[1], ppt_ax.get_legend_handles_labels()[0]))
            assert set(report_lines) == {plots.LABELS[s] for s in benchmark.COURSE_SOLVERS}
            assert set(ppt_lines) == {plots.LABELS[s] for s in plots.PPT_SOLVERS}
            assert ppt_ax.get_xlabel() == report_ax.get_xlabel() and ppt_ax.get_ylabel() == report_ax.get_ylabel()
            assert ppt_ax.xaxis.label.get_fontsize() == ppt_ax.yaxis.label.get_fontsize() == 10
            assert all(t.get_fontsize() == 10 for t in [*ppt_ax.get_xticklabels(), *ppt_ax.get_yticklabels(),
                                                       *ppt_ax.get_legend().get_texts()])
            for label, line in ppt_lines.items():
                original = report_lines[label]
                assert line.get_linewidth() == 2.4 and original.get_linewidth() == 1.8
                assert line.get_color() == original.get_color() and line.get_linestyle() == original.get_linestyle()
                np.testing.assert_array_equal(line.get_xdata(), original.get_xdata())
                np.testing.assert_array_equal(line.get_ydata(), original.get_ydata())
    for prefix in ("", "ppt_"):
        for ax in captured_figures[f"{prefix}fig3_scalability"].axes:
            sa = next(line for line in ax.lines if line.get_label() == "SA")
            np.testing.assert_array_equal(sa.get_xdata(), [0, 1, 2])
            assert np.isnan(sa.get_ydata()[1])


def test_ppt_figures_require_two_core_solvers_in_corresponding_records(tmp_path, captured_figures):
    args = argparse.Namespace(output_dir=str(tmp_path), K=8, Q=8, patch_size=16, seed=42)
    main = [record("sa"), record("hill_climbing"),
            record("budgeted_random", problem="B"), record("pmx_repair", problem="B")]
    scale = [record(solver, experiment="course_scalability", patch_size=patch_size)
             for solver in ("hill_climbing", "sparse_ga") for patch_size in (8, 16)]
    artifacts = plots.make_figures(main + scale, main, args)
    assert set(artifacts) == {"fig1_convergence_problem_a", "fig2_kstar_cdf_problem_b",
                              "ppt_fig2_kstar_cdf_problem_b", "fig3_scalability"}


def test_tables_full_denominator_censoring_and_missing_solvers():
    rows = [record(problem="B", K=None, k_star=k, fooled=k is not None) for k in [2, 4, None, None, None]]
    table = plots.comparison_table(rows, ["sa", "hill_climbing"])
    assert "∞ (4–∞)" in table and "40.000" in table
    assert "Hill Climbing | — | —" in table


def test_benchmark_defaults_and_problem_selection(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(benchmark, "read_manifest", lambda *args: [{"image_id": "a"}])
    monkeypatch.setattr(benchmark, "audit_sample", lambda store, sample, settings, model, **kw: calls.append((settings, kw)))
    settings = {"manifest": "unused", "output_dir": str(tmp_path / "records")}
    benchmark.main([], evaluator=SimpleNamespace(image_size=32), config=settings)
    assert len(calls) == 12
    assert {s["solver"] for s, _ in calls} == set(benchmark.COURSE_SOLVERS)
    assert all(s["Q"] == 2000 and s["seed"] == 42 and kw["controls"] and kw["save_perms"] for s, kw in calls)
    assert all(s["K"] == (8 if s["problem"] == "A" else None) for s, _ in calls)
    calls.clear()
    benchmark.main(["--problems", "A", "--solvers", "hill_climbing", "--extra-seeds", "43"],
                   evaluator=SimpleNamespace(image_size=32), config=settings)
    assert len(calls) == 1 and calls[0][0]["problem"] == "A"


@pytest.mark.parametrize("args", [[], ["--records", "missing", "--render-cases", "-1"],
                                 ["--records", "missing", "--patch-size", "0"]])
def test_plot_argument_validation(tmp_path, args):
    with pytest.raises(SystemExit):
        plots.main([*args, "--output-dir", str(tmp_path / "plots")])


def test_plot_missing_empty_and_ambiguous_records(tmp_path):
    args = ["--records", str(tmp_path / "records.jsonl"), "--output-dir", str(tmp_path / "plots")]
    with pytest.raises(FileNotFoundError):
        plots.main(args)
    (tmp_path / "records.jsonl").write_text("")
    with pytest.raises(SystemExit):
        plots.main(args)
    for field, value in (("model", "other"), ("Q", 4), ("experiment", "other")):
        rows = [record(experiment="legacy"), record(**{field: value})]
        (tmp_path / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        with pytest.raises(SystemExit):
            plots.main(args)


def test_render_cases_empty_does_not_create_model(tmp_path, monkeypatch):
    monkeypatch.setattr(plots, "get_evaluator", lambda *a: pytest.fail("No cases need evaluation"))
    artifacts = plots.render_cases([record()], argparse.Namespace(render_cases=1, output_dir=str(tmp_path)), None)
    assert artifacts["cases"] == []
    assert json.loads(Path(artifacts["cases_manifest"]).read_text()) == []


@pytest.mark.parametrize("limit", [0, 3, 6, 7, 8, 20])
def test_render_cases_prioritizes_confidence_main_solvers_and_distinct_images(tmp_path, monkeypatch, limit):
    def case(key, image_id, solver="sa", **kwargs):
        return {**record(solver, image_id, problem="B", fooled=True, k_star=2, same_k_mask_correct=True),
                "record_key": key, "_record_dir": str(tmp_path), "perm_path": "swap.npy",
                "image_path": f"{image_id}.png", "true_label": 0, **kwargs}
    rows = [case("high_confidence", "z", clean_margin=-9),
            case("repeat_z", "z", "sparse_memetic_ga", clean_margin=-8),
            case("low_confidence", "a", clean_margin=-2),
            case("repeat_a", "a", clean_margin=-1),
            case("non_main", "b", "pmx_repair", clean_margin=-100),
            case("larger_k", "c", "sparse_memetic_ga", clean_margin=-200, k_star=4),
            case("problem_a", "d", clean_margin=-300, problem="A"),
            case("unmasked", "e", "sparse_memetic_ga", clean_margin=-10, same_k_mask_correct=False),
            case("not_fooled", "f", clean_margin=-1000, fooled=False),
            case("no_perm", "g", clean_margin=-1000, perm_path=None)]
    np.save(tmp_path / "swap.npy", np.array([1, 0, 2, 3]))
    model, manager, patches = object(), SimpleNamespace(num_patches=4), object()
    rendered = []
    monkeypatch.setattr(plots, "get_evaluator", lambda settings, evaluator: model)
    monkeypatch.setattr(plots, "manager_for", lambda model, row: manager)
    monkeypatch.setattr(plots, "load_patches", lambda row, manager, model: patches)
    def capture(path, evaluator, patch_manager, image_patches, true_label, perm, **kwargs):
        assert evaluator is model and patch_manager is manager and image_patches is patches
        rendered.append(str(path))
        return {"output_path": str(path)}
    monkeypatch.setattr(plots, "save_four_panel_figure", capture)
    artifacts = plots.render_cases(list(reversed(rows)), argparse.Namespace(render_cases=limit, output_dir=str(tmp_path)), model)
    reports = json.loads(Path(artifacts["cases_manifest"]).read_text())
    expected = ["high_confidence", "low_confidence", "non_main", "larger_k", "problem_a", "unmasked", "repeat_z", "repeat_a"]
    assert [r["record_key"] for r in reports] == expected[:limit]
    assert len({r["image_id"] for r in reports[:6]}) == min(limit, 6)
    assert artifacts["cases"] == rendered and len(set(rendered)) == len(reports)
