"""Traditional local-region PMX and swap mutation with Hamming repair."""

import numpy as np
from .base import (prepare, make_result, validate_ga_config, evaluate_population,
                   rank_population, tournament)
from .permutation_ops import identity_permutation, sample_bounded_permutation, repair_to_hamming_ball


def _pmx(parent_a, parent_b, rng):
    """PMX on local alleles 0..m-1; copy a segment from a into b."""
    n = len(parent_a)
    left, right = sorted(rng.choice(n + 1, size=2, replace=False))
    child = np.full(n, -1, dtype=np.int64)
    child[left:right] = parent_a[left:right]
    inverse_b = np.empty(n, dtype=np.int64)
    inverse_b[parent_b] = np.arange(n)
    copied = set(parent_a[left:right])
    for index in range(left, right):
        value = parent_b[index]
        if value in copied:
            continue
        destination = index
        while left <= destination < right:
            destination = inverse_b[parent_a[destination]]
        child[destination] = value
    missing = child == -1
    child[missing] = parent_b[missing]
    return child


class PMXRepairGASolver:
    def __init__(self, pop_size: int = 32, num_elites: int = 4,
                 crossover_prob: float = 0.8, mutation_prob: float = 0.3):
        validate_ga_config(pop_size, num_elites, crossover_prob, mutation_prob)
        self.pop_size, self.num_elites = pop_size, num_elites
        self.crossover_prob, self.mutation_prob = crossover_prob, mutation_prob

    def solve(self, budget_eval, problem: str = "A", rng: np.random.Generator | None = None):
        rng, region, cap, done = prepare(budget_eval, problem, rng)
        if done:
            return make_result(budget_eval, type(self).__name__, problem)
        n = budget_eval.num_patches
        initial = [identity_permutation(n)] + [sample_bounded_permutation(n, cap, rng, region)
                                               for _ in range(self.pop_size - 1)]
        population = evaluate_population(budget_eval, [repair_to_hamming_ball(p, cap, rng) for p in initial])
        stalled = 0
        while budget_eval.remaining_queries and stalled < 8:
            order = rank_population(*population, problem)
            count = min(self.num_elites, len(order))
            elites = tuple(array[order[:count]] for array in population)
            children = []
            for _ in range(self.pop_size - count):
                a = tournament(population, problem, rng)
                b = tournament(population, problem, rng)
                local_a, local_b = np.searchsorted(region, a[region]), np.searchsorted(region, b[region])
                local = _pmx(local_a, local_b, rng) if rng.random() < self.crossover_prob else local_a.copy()
                if rng.random() < self.mutation_prob:
                    i, j = rng.choice(len(region), 2, replace=False)
                    local[i], local[j] = local[j], local[i]
                child = identity_permutation(n)
                child[region] = region[local]
                children.append(repair_to_hamming_ball(child, cap, rng))
            before = budget_eval.nfe_used
            evaluated = evaluate_population(budget_eval, children)
            population = tuple(np.concatenate((elite, child)) for elite, child in zip(elites, evaluated))
            stalled = stalled + 1 if before == budget_eval.nfe_used else 0
        return make_result(budget_eval, type(self).__name__, problem)
