"""Feasible sparse-cycle evolution with optional charged local refinement."""

import numpy as np
from .base import (prepare, make_result, validate_ga_config, evaluate_population,
                   rank_population, tournament, merge_population)
from .permutation_ops import (
    identity_permutation, sample_random_derangement_k, sparse_cycle_crossover,
    propose_bounded_neighbor, displaced_indices, revert_index, hamming_distance,
)


class SparseMemeticGASolver:
    def __init__(self, pop_size: int = 32, num_elites: int = 4,
                 crossover_prob: float = 0.85, mutation_prob: float = 0.5,
                 enable_local_search: bool = True, intensify_every: int = 3,
                 intensify_candidates: int = 16, init_max_k: int | None = 8):
        validate_ga_config(pop_size, num_elites, crossover_prob, mutation_prob)
        if not isinstance(intensify_every, int) or intensify_every <= 0 or not isinstance(intensify_candidates, int) or intensify_candidates <= 0:
            raise ValueError("Intensification frequency and candidate count must be positive integers")
        if init_max_k is not None and (isinstance(init_max_k, bool) or not isinstance(init_max_k, int) or init_max_k < 2):
            raise ValueError("init_max_k must be None or an integer >= 2")
        self.init_max_k = init_max_k
        self.pop_size, self.num_elites = pop_size, num_elites
        self.crossover_prob, self.mutation_prob = crossover_prob, mutation_prob
        self.enable_local_search = enable_local_search
        self.intensify_every, self.intensify_candidates = intensify_every, intensify_candidates

    def _initialize(self, n, region, cap, rng):
        init_cap = cap if self.init_max_k is None else min(cap, self.init_max_k)
        radii = list(range(2, init_cap + 1, 2)) or [2]
        return [identity_permutation(n)] + [
            sample_random_derangement_k(n, radii[i % len(radii)], rng, region)
            for i in range(self.pop_size - 1)]

    def _backward_prune(self, budget_eval):
        """Restart after successful passes; stop only when irreducible or out of NFE."""
        current = budget_eval.best_fooled_perm.copy()
        margin = budget_eval.best_fooled_margin
        while hamming_distance(current) > 2 and budget_eval.remaining_queries:
            changed = False
            for i in displaced_indices(current):
                if current[i] == i:
                    continue
                if hamming_distance(current) <= 2 or not budget_eval.remaining_queries:
                    break
                candidate = revert_index(current, int(i))
                margins, fooled = budget_eval.evaluate(candidate)
                if not len(margins):
                    break
                if fooled[0] or margins[0] > 0:
                    current, margin, changed = candidate, float(margins[0]), True
            if not changed:
                break
        return current[None, :], np.array([margin], dtype=np.float32), np.array([True])

    def _intensify(self, budget_eval, region, cap, rng):
        count = min(self.intensify_candidates, budget_eval.remaining_queries)
        best = budget_eval.best_perm
        candidates, seen = [], {best.tobytes()}
        # Rejection only deduplicates proposals; none of these candidates need repair.
        for _ in range(max(32, count * 32)):
            candidate = propose_bounded_neighbor(best, cap, region, rng, probs=(0.5, 0.5, 0.0))
            key = candidate.tobytes()
            if key not in seen:
                candidates.append(candidate)
                seen.add(key)
            if len(candidates) == count:
                break
        if candidates:
            return evaluate_population(budget_eval, candidates)
        return (np.empty((0, len(best)), dtype=np.int64), np.empty(0, dtype=np.float32), np.empty(0, dtype=bool))

    def solve(self, budget_eval, problem: str = "A", rng: np.random.Generator | None = None):
        rng, region, cap, done = prepare(budget_eval, problem, rng)
        if done:
            return make_result(budget_eval, type(self).__name__, problem)
        population = evaluate_population(budget_eval, self._initialize(budget_eval.num_patches, region, cap, rng))
        generation, stalled, last_pruned_k = 0, 0, None
        while True:
            found_k = budget_eval.best_fooled_k
            if (problem == "B" and self.enable_local_search and found_k is not None and found_k > 2
                    and (last_pruned_k is None or found_k < last_pruned_k) and budget_eval.remaining_queries):
                pruned = self._backward_prune(budget_eval)
                population = merge_population(population, pruned, self.pop_size, problem)
                last_pruned_k = budget_eval.best_fooled_k
            if (not budget_eval.remaining_queries or stalled >= 8
                    or (problem == "B" and budget_eval.best_fooled_k is not None and budget_eval.best_fooled_k <= 2)):
                break
            active_cap = cap
            if problem == "B" and budget_eval.best_fooled_k is not None:
                active_cap = min(cap, max(2, budget_eval.best_fooled_k - 1))
            order = rank_population(*population, problem)
            count = min(self.num_elites, len(order))
            elites = tuple(array[order[:count]] for array in population)
            children = []
            for _ in range(self.pop_size - count):
                a, b = tournament(population, problem, rng), tournament(population, problem, rng)
                if rng.random() < self.crossover_prob:
                    child = sparse_cycle_crossover(a, b, active_cap, rng)
                elif hamming_distance(a) <= active_cap:
                    child = a.copy()
                else:
                    # Pack a parent's whole cycles into the tightened ball, without repair.
                    child = sparse_cycle_crossover(a, a, active_cap, rng)
                if rng.random() < self.mutation_prob:
                    child = propose_bounded_neighbor(child, active_cap, region, rng)
                children.append(child)
            before = budget_eval.nfe_used
            evaluated = evaluate_population(budget_eval, children)
            population = tuple(np.concatenate((elite, child)) for elite, child in zip(elites, evaluated))
            generation += 1
            if (problem == "A" and self.enable_local_search and generation % self.intensify_every == 0
                    and budget_eval.remaining_queries):
                population = merge_population(population, self._intensify(budget_eval, region, cap, rng), self.pop_size, problem)
            stalled = stalled + 1 if before == budget_eval.nfe_used else 0
        return make_result(budget_eval, type(self).__name__, problem)
