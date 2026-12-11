import numpy as np
import pytest

from src.solvers.permutation_ops import (
    identity_permutation, validate_permutation, hamming_distance, hamming_distance_batch,
    displaced_indices, extract_nontrivial_cycles, cycles_to_permutation, revert_index,
    repair_to_hamming_ball, sample_random_derangement_k, sample_bounded_permutation,
    propose_bounded_neighbor, sparse_cycle_crossover,
)
from src.solvers.pmx_repair_ga import _pmx


def test_cycle_round_trip_and_displaced_partition():
    rng = np.random.default_rng(2)
    for n in range(1, 50):
        perm = rng.permutation(n)
        cycles = extract_nontrivial_cycles(perm)
        flat = [v for cycle in cycles for v in cycle]
        assert len(flat) == len(set(flat)) == hamming_distance(perm)
        assert set(flat) == set(displaced_indices(perm))
        assert all(len(c) >= 2 and c[0] == min(c) for c in cycles)
        np.testing.assert_array_equal(cycles_to_permutation(n, cycles), perm)
    np.testing.assert_array_equal(hamming_distance_batch(np.array([[0, 1, 2], [1, 2, 0]])), [0, 3])


def test_revert_index_fixes_one_or_two_and_preserves_region():
    perm = cycles_to_permutation(10, [(1, 3), (4, 7, 9)])
    original = perm.copy()
    for i in range(10):
        new = revert_index(perm, i)
        validate_permutation(new, movable_region=np.array([1, 3, 4, 7, 9]))
        assert new[i] == i and new is not perm
        difference = hamming_distance(perm) - hamming_distance(new)
        assert difference in ([1, 2] if perm[i] != i else [0])
    np.testing.assert_array_equal(perm, original)


@pytest.mark.parametrize("cap", [0, 1, 2, 3, 4, 8, 20])
def test_repair_and_bounded_sampling(cap):
    rng = np.random.default_rng(17)
    region = np.array([0, 2, 3, 5, 7, 8, 11, 15])
    for _ in range(30):
        perm = sample_random_derangement_k(16, 8, rng, region)
        repaired = repair_to_hamming_ball(perm, cap, rng)
        validate_permutation(repaired, 16, region, cap)
        validate_permutation(sample_bounded_permutation(16, cap, rng, region), 16, region, cap)
        if cap < 2:
            assert hamming_distance(repaired) == 0


@pytest.mark.parametrize("k", [0, 2, 3, 4, 5, 6, 7, 8])
def test_exact_derangement_and_region_lock(k):
    rng = np.random.default_rng(k)
    region = np.array([15, 13, 11, 9, 7, 5, 3, 1])
    for _ in range(40):
        perm = sample_random_derangement_k(16, k, rng, region)
        validate_permutation(perm, 16, region, k)
        assert perm.dtype == np.int64 and hamming_distance(perm) == k


@pytest.mark.parametrize("k", [-1, 1, 9])
def test_invalid_exact_radius(k):
    with pytest.raises(ValueError):
        sample_random_derangement_k(16, k, np.random.default_rng(1), np.arange(8))


@pytest.mark.parametrize("operator", [0, 1, 2])
@pytest.mark.parametrize("cycle_length", [2, 3, 5])
def test_each_neighbor_operator_500_trials(operator, cycle_length):
    rng = np.random.default_rng(90 + operator)
    region = np.arange(0, 24, 2)
    probs = tuple(float(i == operator) for i in range(3))
    for _ in range(500):
        vertices = rng.choice(region, cycle_length, replace=False)
        perm = cycles_to_permutation(24, [vertices])
        candidate = propose_bounded_neighbor(perm, 10, region, rng, probs)
        validate_permutation(candidate, 24, region, 10)
        difference = hamming_distance(candidate) - cycle_length
        if operator == 0:
            assert difference == 2
            assert set(vertices).issubset(displaced_indices(candidate))
        elif operator == 1:
            assert difference == 0
            assert len(set(displaced_indices(candidate)) - set(vertices)) == 1
        else:
            assert difference == (-2 if cycle_length == 2 else -1)


def test_mixed_neighbor_walk_and_unavailable_operators():
    rng = np.random.default_rng(21)
    region = np.arange(8)
    perm = identity_permutation(16)
    for _ in range(500):
        perm = propose_bounded_neighbor(perm, 6, region, rng)
        validate_permutation(perm, 16, region, 6)
    for cap, region in [(0, np.arange(8)), (1, np.arange(8)), (8, np.array([2]))]:
        np.testing.assert_array_equal(propose_bounded_neighbor(np.arange(16), cap, region, rng), np.arange(16))
    perm = cycles_to_permutation(4, [(0, 1), (2, 3)])
    for _ in range(20):
        assert hamming_distance(propose_bounded_neighbor(perm, 4, np.arange(4), rng)) == 2


def test_sparse_cycle_crossover_uses_only_disjoint_parent_cycles(monkeypatch):
    def no_repair(*args, **kwargs):
        raise AssertionError("Sparse crossover must not repair")
    monkeypatch.setattr("src.solvers.permutation_ops.repair_to_hamming_ball", no_repair)
    a = cycles_to_permutation(16, [(0, 2, 4), (6, 8), (10, 12, 14)])
    b = cycles_to_permutation(16, [(2, 4, 0), (6, 10), (8, 12)])
    allowed = set(extract_nontrivial_cycles(a) + extract_nontrivial_cycles(b))
    rng = np.random.default_rng(1)
    for _ in range(500):
        cap = int(rng.integers(9))
        child = sparse_cycle_crossover(a, b, cap, rng)
        validate_permutation(child, 16, np.arange(0, 16, 2), cap)
        cycles = extract_nontrivial_cycles(child)
        assert set(cycles).issubset(allowed)
        flat = [i for c in cycles for i in c]
        assert len(flat) == len(set(flat))
    child = sparse_cycle_crossover(a, b, 3, rng, {(2, 4, 0): 100})
    assert extract_nontrivial_cycles(child) == [(0, 2, 4)]


def test_pmx_is_a_bijection():
    rng = np.random.default_rng(82)
    for _ in range(500):
        n = int(rng.integers(2, 50))
        validate_permutation(_pmx(rng.permutation(n), rng.permutation(n), rng), n)


@pytest.mark.parametrize("perm", [[0, 0], [0, 2], [-1, 0], [0.0, 1.0], [[0, 1]], [True, False]])
def test_reject_invalid_permutations(perm):
    with pytest.raises(ValueError):
        validate_permutation(np.asarray(perm))


def test_reject_invalid_cycles_and_regions():
    for cycles in [[(0, 1), (1, 2)], [(0, 0)], [(0, 4)], [(1,)]]:
        with pytest.raises(ValueError):
            cycles_to_permutation(4, cycles)
    with pytest.raises(ValueError):
        validate_permutation([1, 0, 2], movable_region=np.array([0, 2]))
    with pytest.raises(ValueError):
        validate_permutation([1, 0, 2], max_k=1)
    with pytest.raises(ValueError):
        sample_bounded_permutation(4, 4, np.random.default_rng(0), [1, 1])
