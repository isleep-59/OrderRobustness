"""Bounded greedy local search with identity restarts after stagnation."""

import numpy as np
from .base import prepare, make_result, objective_key
from .permutation_ops import identity_permutation, propose_bounded_neighbor


class HillClimbingSolver:
    def __init__(self, restart_patience: int = 100):
        if isinstance(restart_patience, bool) or not isinstance(restart_patience, int) or restart_patience <= 0:
            raise ValueError("restart_patience must be a positive integer")
        self.restart_patience = restart_patience

    def solve(self, budget_eval, problem: str = "A", rng: np.random.Generator | None = None):
        rng, region, cap, done = prepare(budget_eval, problem, rng)
        if done:
            return make_result(budget_eval, type(self).__name__, problem)
        current = identity_permutation(budget_eval.num_patches)
        margin, fooled = budget_eval.clean_margin, not budget_eval.clean_correct
        stagnant = 0
        steps = budget_eval.remaining_queries
        # Bound proposals as well as charged queries, including cache-only walks.
        for _ in range(steps):
            if not budget_eval.remaining_queries:
                break
            candidate = propose_bounded_neighbor(current, cap, region, rng)
            margins, errors = budget_eval.evaluate(candidate)
            if not len(margins):
                break
            if objective_key(margins[0], errors[0], candidate, problem) > objective_key(margin, fooled, current, problem):
                current, margin, fooled = candidate, float(margins[0]), bool(errors[0])
                stagnant = 0
            else:
                stagnant += 1
                if stagnant >= self.restart_patience:
                    current = identity_permutation(budget_eval.num_patches)
                    margin, fooled = budget_eval.clean_margin, not budget_eval.clean_correct
                    stagnant = 0
        return make_result(budget_eval, type(self).__name__, problem)
