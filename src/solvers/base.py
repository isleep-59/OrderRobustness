"""Common result, initialization, and objective ordering."""

from dataclasses import dataclass
import numpy as np
from .permutation_ops import hamming_distance, hamming_distance_batch, extract_nontrivial_cycles


@dataclass
class SolverResult:
    solver_name: str
    problem: str
    best_perm: np.ndarray
    best_margin: float
    fooled: bool
    hamming_dist: int
    k_star: int | None
    displaced_cycles: list[list[int]]
    nfe_used: int
    wall_time_sec: float
    convergence_trace: list[tuple[int, float]]


def _check_problem(problem):
    if problem not in ("A", "B"):
        raise ValueError("problem must be 'A' or 'B'")


def problem_fitness(margins: np.ndarray, fooled: np.ndarray, perms: np.ndarray,
                    problem: str) -> np.ndarray:
    """Return the specified margin/penalty scalar.

    The requested 1e4 - 100*k + clip(margin, -50, 50) convention is preserved
    literally. Its finite constants cannot ensure strict lexicographic order
    for arbitrary radii or logits (or distinguish clipped margin ties). Solvers
    therefore use objective_key for comparisons/selection in Problem B.
    """
    _check_problem(problem)
    margins, fooled, perms = np.asarray(margins), np.asarray(fooled, dtype=bool), np.asarray(perms)
    if perms.ndim != 2 or margins.shape != (len(perms),) or fooled.shape != margins.shape:
        raise ValueError("Fitness inputs must have matching batch dimensions")
    if problem == "A":
        return margins
    return np.where(fooled, 1e4 - 100.0 * hamming_distance_batch(perms)
                    + np.clip(margins, -50.0, 50.0), margins)


def objective_key(margin, fooled, perm, problem):
    if problem == "A":
        return (float(margin), bool(fooled))
    return ((1, -hamming_distance(perm), float(margin)) if fooled or margin > 0
            else (0, 0, float(margin)))


def rank_population(perms, margins, fooled, problem):
    return np.array(sorted(range(len(perms)),
                           key=lambda i: objective_key(margins[i], fooled[i], perms[i], problem),
                           reverse=True), dtype=np.int64)


def prepare(budget_eval, problem, rng):
    _check_problem(problem)
    rng = np.random.default_rng() if rng is None else rng
    budget_eval.evaluate_clean()
    region = budget_eval.movable_region
    cap = min(len(region), budget_eval.max_hamming_k if budget_eval.max_hamming_k is not None else len(region))
    return rng, region, cap, cap < 2 or len(region) < 2 or budget_eval.remaining_queries == 0


def make_result(budget_eval, solver_name, problem):
    if problem == "B" and budget_eval.best_fooled_perm is not None:
        perm, margin, fooled = budget_eval.best_fooled_perm, budget_eval.best_fooled_margin, True
    else:
        perm, margin, fooled = budget_eval.best_perm, budget_eval.best_margin, budget_eval.best_fooled
    return SolverResult(
        solver_name, problem, perm.copy(), float(margin), bool(fooled), hamming_distance(perm),
        budget_eval.best_fooled_k, [list(cycle) for cycle in extract_nontrivial_cycles(perm)],
        budget_eval.nfe_used, budget_eval.wall_time_sec, list(budget_eval.convergence_trace),
    )


def validate_ga_config(pop_size, num_elites, crossover_prob, mutation_prob):
    if not isinstance(pop_size, int) or pop_size < 2 or not isinstance(num_elites, int) or not 1 <= num_elites < pop_size:
        raise ValueError("Require pop_size >= 2 and 1 <= num_elites < pop_size")
    if not 0 <= crossover_prob <= 1 or not 0 <= mutation_prob <= 1:
        raise ValueError("Crossover and mutation probabilities must be in [0, 1]")


def evaluate_population(budget_eval, candidates):
    candidates = np.asarray(candidates, dtype=np.int64)
    margins, fooled = budget_eval.evaluate(candidates)
    return candidates[:len(margins)], margins, fooled


def merge_population(population, candidates, size, problem):
    arrays = tuple(np.concatenate((old, new), axis=0) for old, new in zip(population, candidates))
    indices = rank_population(*arrays, problem)[:size]
    return tuple(array[indices] for array in arrays)


def tournament(population, problem, rng):
    perms, margins, fooled = population
    indices = rng.integers(len(perms), size=3)
    return perms[max(indices, key=lambda i: objective_key(margins[i], fooled[i], perms[i], problem))]
