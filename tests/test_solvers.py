import numpy as np
import pytest

from src.data import resolve_movable_region
from src.solvers import (
    BudgetedRandomSolver, SimulatedAnnealingSolver, PMXRepairGASolver, SparseMemeticGASolver,
    HillClimbingSolver, problem_fitness, run_random_k_trials,
)
from src.solvers.base import rank_population
from src.solvers.permutation_ops import (
    validate_permutation, hamming_distance, cycles_to_permutation, extract_nontrivial_cycles,
)


FACTORIES = [
    pytest.param(lambda: BudgetedRandomSolver(batch_size=8), id="random"),
    pytest.param(SimulatedAnnealingSolver, id="sa"),
    pytest.param(HillClimbingSolver, id="hc"),
    pytest.param(lambda: PMXRepairGASolver(pop_size=8, num_elites=2), id="pmx"),
    pytest.param(lambda: SparseMemeticGASolver(pop_size=8, num_elites=2, enable_local_search=False), id="sparse"),
    pytest.param(lambda: SparseMemeticGASolver(pop_size=8, num_elites=2, intensify_every=1), id="memetic"),
    pytest.param(lambda: SparseMemeticGASolver(pop_size=8, num_elites=2, init_max_k=4), id="memetic_init4"),
]


@pytest.mark.parametrize("factory", FACTORIES)
@pytest.mark.parametrize("problem", ["A", "B"])
@pytest.mark.parametrize("regime", ["global", "background_only", "object_only"])
@pytest.mark.parametrize("cap", [0, 4, 8])
def test_solver_matrix(factory, problem, regime, cap, make_budget):
    region = resolve_movable_region(16, regime, np.arange(8))
    budget = make_budget(max_queries=31, max_k=cap, region=region)
    result = factory().solve(budget, problem, np.random.default_rng(11))
    validate_permutation(result.best_perm, 16, region, cap)
    assert result.problem == problem
    assert result.hamming_dist == hamming_distance(result.best_perm)
    assert result.displaced_cycles == [list(c) for c in extract_nontrivial_cycles(result.best_perm)]
    assert result.nfe_used == budget.nfe_used <= 31
    assert result.best_margin >= budget.clean_margin and result.wall_time_sec >= 0
    assert len(budget.evaluator.model.seen) == result.nfe_used + 1
    for slots in budget.evaluator.model.seen:
        validate_permutation(slots.astype(np.int64), 16, region, cap)
    if cap == 0:
        assert result.nfe_used == 0 and result.hamming_dist == 0
        assert not result.fooled and budget.clean_correct and result.k_star is None
        assert result.best_margin == budget.clean_margin
    if result.fooled:
        assert result.k_star >= 2 and result.best_margin > 0
        if problem == "B":
            assert result.k_star == result.hamming_dist
    else:
        assert result.k_star is None


@pytest.mark.parametrize("factory", FACTORIES)
@pytest.mark.parametrize("max_queries,cap,region", [(0, 8, np.arange(16)), (10, 1, np.arange(16)),
                                                 (10, 8, np.array([], dtype=int)), (10, 8, np.array([3]))])
def test_degenerate_domains_only_evaluate_clean(factory, max_queries, cap, region, make_budget):
    budget = make_budget(max_queries=max_queries, max_k=cap, region=region)
    result = factory().solve(budget, "B", np.random.default_rng(1))
    assert result.nfe_used == 0 and not result.fooled
    np.testing.assert_array_equal(result.best_perm, np.arange(16))
    assert len(budget.evaluator.model.seen) == 1


@pytest.mark.parametrize("factory", FACTORIES)
@pytest.mark.parametrize("problem", ["A", "B"])
def test_solvers_cache_saturation_and_tiny_budget(factory, problem, make_budget):
    for queries in [1, 3, 13]:
        budget = make_budget(max_queries=queries, max_k=2, region=np.array([2, 3]), use_cache=True)
        result = factory().solve(budget, problem, np.random.default_rng(0))
        assert result.nfe_used <= min(queries, 1)  # Only one nonidentity permutation exists.
        assert not result.fooled and result.k_star is None
        assert len(budget.evaluator.model.seen) == result.nfe_used + 1


def test_memetic_backward_pruning_finds_planted_minimum(make_budget, monkeypatch):
    budget = make_budget(max_queries=20, max_k=8)
    solver = SparseMemeticGASolver(pop_size=8, num_elites=2, enable_local_search=True)
    planted = cycles_to_permutation(16, [(0, 1), (2, 3), (4, 5)])
    # Supply a known six-patch discovery to isolate and prove pruning, rather
    # than passing because the random initializer already found a two-swap.
    monkeypatch.setattr(solver, "_initialize", lambda *args: [np.arange(16), planted])
    result = solver.solve(budget, "B", np.random.default_rng(22))
    assert result.fooled and result.k_star == result.hamming_dist == 2
    np.testing.assert_array_equal(result.best_perm, cycles_to_permutation(16, [(0, 1)]))
    distances = [hamming_distance(perm) for perm in budget.evaluator.model.seen]
    assert 6 in distances and 4 in distances and 2 in distances
    assert result.nfe_used == len(distances) - 1 == 6


def test_pruning_stops_cleanly_mid_pass(make_budget, monkeypatch):
    budget = make_budget(max_queries=3)
    solver = SparseMemeticGASolver(pop_size=8, num_elites=2)
    planted = cycles_to_permutation(16, [(0, 1), (2, 3), (4, 5)])
    monkeypatch.setattr(solver, "_initialize", lambda *args: [np.arange(16), planted])
    result = solver.solve(budget, "B", np.random.default_rng(0))
    assert result.k_star == 6 and result.nfe_used == 3


def test_elite_intensification_distinct_feasible_and_charged(make_budget):
    budget = make_budget(max_queries=9, max_k=4)
    budget.evaluate_clean()
    solver = SparseMemeticGASolver(intensify_candidates=16)
    perms, margins, fooled = solver._intensify(budget, np.arange(16), 4, np.random.default_rng(0))
    assert len(perms) == len(margins) == len(fooled) == budget.nfe_used == 9
    assert len({p.tobytes() for p in perms}) == 9
    for perm in perms:
        validate_permutation(perm, 16, np.arange(16), 4)


def test_fitness_formula_and_exact_objective_ranking():
    perms = np.stack([np.arange(16), cycles_to_permutation(16, [(0, 1)]),
                      cycles_to_permutation(16, [(0, 1), (2, 3)]),
                      cycles_to_permutation(16, [(4, 5)])])
    margins, fooled = np.array([-1, 1, 20, 3]), np.array([False, True, True, True])
    np.testing.assert_array_equal(problem_fitness(margins, fooled, perms, "A"), margins)
    np.testing.assert_array_equal(problem_fitness(margins, fooled, perms, "B"), [-1, 9801, 9620, 9803])
    np.testing.assert_array_equal(rank_population(perms, margins, fooled, "B"), [3, 1, 2, 0])
    # Exact ordering survives radii where the requested fixed-constant scalar does not.
    large = np.stack([np.arange(196), np.roll(np.arange(196), 1)])
    np.testing.assert_array_equal(rank_population(large, [-1, 1], [False, True], "B"), [1, 0])


@pytest.mark.parametrize("region,k", [(None, 4), (np.arange(8), 4), (np.arange(8, 16), 2), (None, 0)])
def test_random_k_controls_have_exact_radius_and_no_search_charge(region, k, make_budget):
    budget = make_budget()
    report = run_random_k_trials(budget.evaluator, budget.patch_manager, budget.original_patches,
                                 0, k, num_trials=11, movable_region=region, rng=np.random.default_rng(0))
    assert report["n_forwards"] == report["n_trials"] == 11 and budget.nfe_used == 0
    assert report["accuracy"] == np.mean(~report["fooled"])
    assert len(budget.evaluator.model.seen) == 11
    for perm in report["perms"]:
        validate_permutation(perm, 16, region, k)
        assert hamming_distance(perm) == k


@pytest.mark.parametrize("factory", FACTORIES)
def test_seeded_solvers_reproduce(factory, make_budget):
    a = factory().solve(make_budget(), "B", np.random.default_rng(12))
    b = factory().solve(make_budget(), "B", np.random.default_rng(12))
    np.testing.assert_array_equal(a.best_perm, b.best_perm)
    assert a.best_margin == b.best_margin and a.nfe_used == b.nfe_used
    assert a.convergence_trace == b.convergence_trace


def test_random_problem_b_stratifies_large_radii_with_small_budget(make_budget):
    budget = make_budget(max_queries=8, max_k=16)
    BudgetedRandomSolver(batch_size=8).solve(budget, "B", np.random.default_rng(3))
    distances = [hamming_distance(p) for p in budget.evaluator.model.seen[1:]]
    assert min(distances) == 2 and max(distances) >= 10


@pytest.mark.parametrize("value", [True, False, 0, -1, 1.5, "2", None, np.int64(2)])
def test_hill_climbing_invalid_patience(value):
    with pytest.raises(ValueError, match="restart_patience"):
        HillClimbingSolver(value)


@pytest.mark.parametrize("problem", ["A", "B"])
def test_hill_climbing_strict_acceptance_and_restarts(problem, make_budget, monkeypatch):
    from src.solvers import hill_climbing_solver
    identity = np.arange(16)
    p6 = cycles_to_permutation(16, [(0, 1), (2, 3), (4, 5)])
    p4 = cycles_to_permutation(16, [(0, 1), (2, 3)])
    tie4 = cycles_to_permutation(16, [(0, 1), (6, 7)])
    p2 = cycles_to_permutation(16, [(0, 1)])
    bad = cycles_to_permutation(16, [(2, 3)])
    proposals = iter([p6, bad, p4, tie4, bad, bad, p2])
    currents = []

    def propose(current, cap, region, rng):
        assert cap == 8
        np.testing.assert_array_equal(region, np.arange(16))
        currents.append(current.copy())
        return next(proposals)

    monkeypatch.setattr(hill_climbing_solver, "propose_bounded_neighbor", propose)
    budget = make_budget(max_queries=7)
    result = HillClimbingSolver(restart_patience=2).solve(budget, problem, np.random.default_rng(0))
    expected = ([identity, p6, p6, identity, tie4, tie4, identity] if problem == "A" else
                [identity, p6, p6, p4, p4, identity, identity])
    np.testing.assert_array_equal(currents, expected)
    assert result.fooled and result.best_margin == 1
    assert result.nfe_used == 7 and len(budget.evaluator.model.seen) == 8
    np.testing.assert_array_equal(result.best_perm, p6 if problem == "A" else p2)


def test_hill_climbing_bounds_cache_only_proposals(make_budget, monkeypatch):
    from src.solvers import hill_climbing_solver
    currents = []
    def propose(current, *args):
        currents.append(current.copy())
        return cycles_to_permutation(16, [(2, 3)])
    monkeypatch.setattr(hill_climbing_solver, "propose_bounded_neighbor", propose)
    budget = make_budget(max_queries=7, use_cache=True)
    result = HillClimbingSolver(1).solve(budget)
    assert len(currents) == 7 and result.nfe_used == 1
    assert len(budget.evaluator.model.seen) == 2
    np.testing.assert_array_equal(currents, np.tile(np.arange(16), (7, 1)))


def test_hill_climbing_empty_evaluation_stops(make_budget, monkeypatch):
    budget = make_budget()
    calls = []
    def empty(candidate):
        calls.append(candidate)
        return np.array([]), np.array([], dtype=bool)
    monkeypatch.setattr(budget, "evaluate", empty)
    result = HillClimbingSolver().solve(budget)
    assert len(calls) == 1 and result.nfe_used == 0 and result.hamming_dist == 0


@pytest.mark.parametrize("value", [True, False, 0, 1, -2, 2.5, "4", np.int64(4)])
def test_sparse_initialization_invalid_radius(value):
    with pytest.raises(ValueError, match="init_max_k"):
        SparseMemeticGASolver(init_max_k=value)


@pytest.mark.parametrize("problem", ["A", "B"])
@pytest.mark.parametrize("init_max_k,expected", [(4, 4), (8, 8), (None, 16)])
def test_sparse_generation_zero_bounded_radius(problem, init_max_k, expected, make_budget):
    budget = make_budget(max_queries=9, max_k=16)
    solver = SparseMemeticGASolver(pop_size=9, num_elites=2, init_max_k=init_max_k)
    solver.solve(budget, problem, np.random.default_rng(0))
    # The initial population consumes this entire budget before mutation or pruning.
    candidates = budget.evaluator.model.seen[1:]
    assert len(candidates) == 9
    assert max(hamming_distance(p) for p in candidates) == expected
    for perm in candidates:
        validate_permutation(perm.astype(int), 16, max_k=expected)


@pytest.mark.parametrize("cap", [2, 3, 4, 8])
def test_default_initialization_unchanged_for_small_cap(cap):
    region = np.arange(8, 16)
    bounded = SparseMemeticGASolver()._initialize(16, region, cap, np.random.default_rng(3))
    original = SparseMemeticGASolver(init_max_k=None)._initialize(16, region, cap, np.random.default_rng(3))
    np.testing.assert_array_equal(bounded, original)
    for perm in bounded:
        validate_permutation(perm, 16, region, cap)
