"""Budgeted random search and exact-radius zero-search controls."""

import numpy as np
from .base import prepare, make_result
from .permutation_ops import (
    _nonnegative_int, _region, sample_bounded_permutation, sample_random_derangement_k,
)


class BudgetedRandomSolver:
    def __init__(self, batch_size: int = 64):
        self.batch_size = _nonnegative_int(batch_size, "batch_size")
        if not self.batch_size:
            raise ValueError("batch_size must be positive")

    def solve(self, budget_eval, problem: str = "A", rng: np.random.Generator | None = None):
        rng, region, cap, done = prepare(budget_eval, problem, rng)
        stalled, draw = 0, 0
        radius_order = rng.permutation(np.arange(2, cap + 1))
        while not done and budget_eval.remaining_queries and stalled < 8:
            candidates = []
            for _ in range(min(self.batch_size, budget_eval.remaining_queries)):
                if problem == "B":
                    # A shuffled sweep covers the entire radius range even when
                    # Q is small; alternate it with a geometric small-k bias.
                    if draw % (2 * (cap - 1)) == 0 and draw:
                        rng.shuffle(radius_order)
                    k = (int(radius_order[(draw // 2) % (cap - 1)]) if draw % 2 == 0
                         else min(cap, 1 + int(rng.geometric(0.5))))
                    candidate = sample_random_derangement_k(budget_eval.num_patches, k, rng, region)
                else:
                    candidate = sample_bounded_permutation(budget_eval.num_patches, cap, rng, region)
                candidates.append(candidate)
                draw += 1
            before = budget_eval.nfe_used
            budget_eval.evaluate(np.stack(candidates))
            stalled = stalled + 1 if budget_eval.nfe_used == before else 0
        # Eight cache-only batches terminate finite/exhausted search spaces.
        return make_result(budget_eval, type(self).__name__, problem)


def run_random_k_trials(evaluator, patch_manager, original_patches, true_label: int,
                        k: int, num_trials: int = 5, rng: np.random.Generator | None = None,
                        movable_region=None) -> dict:
    """Independent exact-k controls; do not select a best trial or charge search NFE.

    Use R=all for Global/Paired Random-k and R=foreground for Object-Only.
    Paired controls pass the searched solution's actual displaced count as k.
    Control forwards are reported separately as n_forwards; invalid k (including
    k>|R|) raises rather than silently changing the baseline's radius.
    """
    trials = _nonnegative_int(num_trials, "num_trials")
    if trials == 0:
        raise ValueError("num_trials must be positive")
    rng = np.random.default_rng() if rng is None else rng
    region = _region(patch_manager.num_patches, movable_region)
    perms = np.stack([sample_random_derangement_k(patch_manager.num_patches, k, rng, region)
                      for _ in range(trials)])
    margins, fooled = [], []
    for start in range(0, trials, evaluator.eval_batch_size):
        images = patch_manager.reconstruct_from_patches(original_patches, perms[start:start + evaluator.eval_batch_size])
        m, f = evaluator.compute_cw_margin(evaluator.get_logits(images), true_label)
        margins.extend(m)
        fooled.extend(f)
    fooled = np.asarray(fooled, dtype=bool)
    return {"perms": perms, "margins": np.asarray(margins, dtype=np.float32), "fooled": fooled,
            "accuracy": float(np.mean(~fooled)), "n_trials": trials, "n_forwards": trials}
