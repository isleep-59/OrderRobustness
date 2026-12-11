"""Gather permutations: destination i receives the original patch perm[i]."""

from collections.abc import Sequence
import numpy as np


def _nonnegative_int(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return int(value)


def _region(n, movable_region):
    if movable_region is None:
        return np.arange(n, dtype=np.int64)
    region = np.asarray(movable_region)
    if region.ndim != 1 or (region.size and region.dtype.kind not in "iu"):
        raise ValueError("movable_region must be a 1D integer array")
    if np.any(region < 0) or np.any(region >= n) or len(np.unique(region)) != len(region):
        raise ValueError("movable_region must contain distinct indices in [0, n)")
    return np.sort(region.astype(np.int64))


def identity_permutation(n: int) -> np.ndarray:
    return np.arange(_nonnegative_int(n, "n"), dtype=np.int64)


def validate_permutation(perm: np.ndarray, n: int | None = None,
                         movable_region: np.ndarray | None = None,
                         max_k: int | None = None) -> np.ndarray:
    perm = np.asarray(perm)
    if perm.ndim != 1 or (perm.size and perm.dtype.kind not in "iu"):
        raise ValueError("perm must be a 1D integer array")
    n = len(perm) if n is None else _nonnegative_int(n, "n")
    if len(perm) != n or not np.array_equal(np.sort(perm), np.arange(n)):
        raise ValueError("perm must be a bijection of [0, n)")
    perm = perm.astype(np.int64, copy=False)
    if movable_region is not None:
        locked = np.ones(n, dtype=bool)
        locked[_region(n, movable_region)] = False
        if np.any(perm[locked] != np.flatnonzero(locked)):
            raise ValueError("perm moves a locked slot")
    if max_k is not None and hamming_distance(perm) > _nonnegative_int(max_k, "max_k"):
        raise ValueError("perm exceeds the Hamming bound")
    return perm


def hamming_distance(perm: np.ndarray) -> int:
    perm = np.asarray(perm)
    if perm.ndim != 1:
        raise ValueError("perm must be 1D")
    return int(np.count_nonzero(perm != np.arange(len(perm))))


def hamming_distance_batch(perms: np.ndarray) -> np.ndarray:
    perms = np.asarray(perms)
    if perms.ndim != 2:
        raise ValueError("perms must be 2D")
    return np.count_nonzero(perms != np.arange(perms.shape[1]), axis=1)


def displaced_indices(perm: np.ndarray) -> np.ndarray:
    perm = np.asarray(perm)
    if perm.ndim != 1:
        raise ValueError("perm must be 1D")
    return np.flatnonzero(perm != np.arange(len(perm)))


def extract_nontrivial_cycles(perm: np.ndarray) -> list[tuple[int, ...]]:
    perm = validate_permutation(perm)
    visited = np.zeros(len(perm), dtype=bool)
    cycles = []
    for start in displaced_indices(perm):
        if visited[start]:
            continue
        cycle, i = [], int(start)
        while not visited[i]:
            visited[i] = True
            cycle.append(i)
            i = int(perm[i])
        cycles.append(tuple(cycle))
    return cycles


def cycles_to_permutation(n: int, cycles: Sequence[Sequence[int]]) -> np.ndarray:
    perm = identity_permutation(n)
    used = set()
    for cycle in cycles:
        vertices = np.asarray(cycle)
        if vertices.ndim != 1 or len(vertices) < 2 or vertices.dtype.kind not in "iu":
            raise ValueError("cycles must have at least two integer vertices")
        if np.any(vertices < 0) or np.any(vertices >= n):
            raise ValueError("cycle vertex out of range")
        if len(set(vertices)) != len(vertices) or used.intersection(vertices):
            raise ValueError("cycles must be vertex-disjoint")
        used.update(vertices)
        perm[vertices] = np.roll(vertices, -1)
    return perm


def revert_index(perm: np.ndarray, i: int) -> np.ndarray:
    result = validate_permutation(perm).copy()
    i = _nonnegative_int(i, "i")
    if i >= len(result):
        raise ValueError("i out of range")
    if result[i] != i:
        j = int(np.flatnonzero(result == i)[0])
        result[i], result[j] = result[j], result[i]
    return result


def repair_to_hamming_ball(perm: np.ndarray, max_k: int, rng: np.random.Generator) -> np.ndarray:
    max_k = _nonnegative_int(max_k, "max_k")
    result = validate_permutation(perm).copy()
    while hamming_distance(result) > max_k:
        result = revert_index(result, int(rng.choice(displaced_indices(result))))
    return result


def sample_random_derangement_k(n: int, k: int, rng: np.random.Generator,
                                movable_region: np.ndarray | None = None) -> np.ndarray:
    result = identity_permutation(n)
    region = _region(n, movable_region)
    k = _nonnegative_int(k, "k")
    if k == 1 or k > len(region):
        raise ValueError("k must be 0 or between 2 and the movable region size")
    if k == 0:
        return result
    slots = rng.choice(region, size=k, replace=False)
    # Rejection from uniform permutations is uniform over derangements.
    values = rng.permutation(slots)
    while np.any(values == slots):
        values = rng.permutation(slots)
    result[slots] = values
    return result


def sample_bounded_permutation(n: int, max_k: int, rng: np.random.Generator,
                               movable_region: np.ndarray | None = None) -> np.ndarray:
    """Sample uniformly over feasible radii, then supports/derangements.

    This deliberately does not claim uniformity over the entire Hamming ball.
    """
    region = _region(_nonnegative_int(n, "n"), movable_region)
    cap = min(_nonnegative_int(max_k, "max_k"), len(region))
    k = int(rng.choice(np.r_[0, np.arange(2, cap + 1)]))
    return sample_random_derangement_k(n, k, rng, region)


def propose_bounded_neighbor(perm: np.ndarray, max_k: int, movable_region: np.ndarray,
                             rng: np.random.Generator,
                             probs: tuple[float, float, float] = (0.45, 0.40, 0.15)) -> np.ndarray:
    perm = validate_permutation(perm, movable_region=movable_region, max_k=max_k)
    region = _region(len(perm), movable_region)
    weights = np.asarray(probs, dtype=float)
    if weights.shape != (3,) or not np.all(np.isfinite(weights)) or np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("probs must contain three nonnegative finite weights with positive sum")
    if max_k < 2 or len(region) < 2:
        return perm.copy()
    moved = displaced_indices(perm)
    fixed = region[perm[region] == region]
    k = len(moved)
    available = np.array([k <= max_k - 2 and len(fixed) >= 2,
                          k >= 2 and len(fixed) >= 1, k >= 2])
    weights *= available
    if not weights.sum():
        # An explicitly disabled operator is never selected.
        return perm.copy()
    operator = int(rng.choice(3, p=weights / weights.sum()))
    result = perm.copy()
    if operator == 0:
        i, j = rng.choice(fixed, size=2, replace=False)
    elif operator == 1:
        i = int(rng.choice(moved))
        j = int(np.flatnonzero(perm == i)[0])
        result = revert_index(perm, i)
        i = int(rng.choice(fixed))
    else:
        return revert_index(perm, int(rng.choice(moved)))
    result[i], result[j] = result[j], result[i]
    return result


def _canonical_cycle(cycle):
    cycle = tuple(cycle)
    index = cycle.index(min(cycle))
    return cycle[index:] + cycle[:index]


def sparse_cycle_crossover(parent_a: np.ndarray, parent_b: np.ndarray, max_k: int,
                           rng: np.random.Generator,
                           cycle_scores: dict[tuple[int, ...], float] | None = None) -> np.ndarray:
    parent_a = validate_permutation(parent_a)
    parent_b = validate_permutation(parent_b, n=len(parent_a))
    max_k = _nonnegative_int(max_k, "max_k")
    cycles = sorted(set(map(_canonical_cycle, extract_nontrivial_cycles(parent_a)
                            + extract_nontrivial_cycles(parent_b))))
    rng.shuffle(cycles)
    if cycle_scores is not None:
        scores = {_canonical_cycle(c): score for c, score in cycle_scores.items()}
        cycles.sort(key=lambda c: scores.get(c, 0.0), reverse=True)
    used, chosen = set(), []
    for cycle in cycles:
        if not used.intersection(cycle) and len(used) + len(cycle) <= max_k:
            chosen.append(cycle)
            used.update(cycle)
    return cycles_to_permutation(len(parent_a), chosen)
