"""Geometrically cooled bounded simulated annealing."""

import numpy as np
from .base import prepare, make_result, problem_fitness, objective_key
from .permutation_ops import identity_permutation, propose_bounded_neighbor


class SimulatedAnnealingSolver:
    def __init__(self, t0: float = 1.0, t_end: float = 0.01):
        if not np.isfinite(t0) or not np.isfinite(t_end) or t0 <= 0 or t_end <= 0:
            raise ValueError("Annealing temperatures must be finite and positive")
        self.t0, self.t_end = t0, t_end

    def solve(self, budget_eval, problem: str = "A", rng: np.random.Generator | None = None):
        rng, region, cap, done = prepare(budget_eval, problem, rng)
        if done:
            return make_result(budget_eval, type(self).__name__, problem)
        current = identity_permutation(budget_eval.num_patches)
        margin, fooled = budget_eval.clean_margin, not budget_eval.clean_correct
        steps = budget_eval.remaining_queries
        # A finite proposal horizon also prevents cache-only infinite walks.
        for step in range(steps):
            if not budget_eval.remaining_queries:
                break
            candidate = propose_bounded_neighbor(current, cap, region, rng)
            margins, errors = budget_eval.evaluate(candidate)
            if not len(margins):
                break
            scores = problem_fitness(np.array([margin, margins[0]]), np.array([fooled, errors[0]]),
                                     np.stack([current, candidate]), problem)
            delta = float(scores[1] - scores[0])
            better = objective_key(margins[0], errors[0], candidate, problem) >= objective_key(margin, fooled, current, problem)
            if problem == "B":
                delta = max(abs(delta), 1.0) * (1 if better else -1)
            temperature = self.t0 * (self.t_end / self.t0) ** (step / max(1, steps - 1))
            if better or rng.random() < np.exp(min(0.0, delta / temperature)):
                current, margin, fooled = candidate, float(margins[0]), bool(errors[0])
        return make_result(budget_eval, type(self).__name__, problem)
