"""Validation, exact image-forward accounting, caching, and both objectives."""

import time
import numpy as np
from src.solvers.permutation_ops import (
    _nonnegative_int, _region, hamming_distance, identity_permutation, validate_permutation,
)


class QueryBudgetEvaluator:
    def __init__(self, evaluator, patch_manager, original_patches, true_label,
                 max_queries: int, movable_region=None, max_hamming_k: int | None = None,
                 use_cache: bool = False):
        self.evaluator, self.patch_manager = evaluator, patch_manager
        patch_manager._validate_patches(original_patches)
        self.original_patches = original_patches.detach().to(evaluator.device).clone()
        self.true_label = _nonnegative_int(true_label, "true_label")
        self.num_patches = patch_manager.num_patches
        self.max_queries = _nonnegative_int(max_queries, "max_queries")
        self.movable_region = _region(self.num_patches, movable_region)
        self.max_hamming_k = (None if max_hamming_k is None
                              else _nonnegative_int(max_hamming_k, "max_hamming_k"))
        self.use_cache = use_cache
        self.nfe_used = 0
        self.best_margin = -float("inf")
        self.best_perm = identity_permutation(self.num_patches)
        self.best_fooled = False
        self.best_fooled_k = None
        self.best_fooled_perm = None
        self.best_fooled_margin = None
        self.convergence_trace = []
        self.clean_logits = self.clean_margin = self.clean_pred = self.clean_correct = None
        self._cache = {}
        self._started_at = None

    @property
    def remaining_queries(self) -> int:
        return self.max_queries - self.nfe_used

    @property
    def wall_time_sec(self) -> float:
        """Elapsed audit time, including search overhead and the clean forward."""
        return 0.0 if self._started_at is None else time.perf_counter() - self._started_at

    def _track(self, perm, margin, fooled):
        margin, fooled = float(margin), bool(fooled)
        if not self.convergence_trace or margin > self.best_margin:
            self.best_margin, self.best_perm, self.best_fooled = margin, perm.copy(), fooled
            self.convergence_trace.append((self.nfe_used, margin))
        elif margin == self.best_margin and fooled and not self.best_fooled:
            # A zero-margin tie can be an argmax error even when clean is correct.
            self.best_perm, self.best_fooled = perm.copy(), True
        if fooled or margin > 0:
            k = hamming_distance(perm)
            if self.best_fooled_k is None or k < self.best_fooled_k or (k == self.best_fooled_k and margin > self.best_fooled_margin):
                self.best_fooled_k, self.best_fooled_perm = k, perm.copy()
                self.best_fooled_margin = margin

    def evaluate_clean(self) -> dict:
        """Evaluate identity once for free; initialize both incumbents and cache."""
        if self.clean_logits is None:
            if self._started_at is None:
                self._started_at = time.perf_counter()
            identity = identity_permutation(self.num_patches)
            images = self.patch_manager.reconstruct_from_patches(self.original_patches, identity)
            self.clean_logits = self.evaluator.get_logits(images)
            margins, fooled = self.evaluator.compute_cw_margin(self.clean_logits, self.true_label)
            self.clean_margin = float(margins[0])
            self.clean_pred = int(self.clean_logits.argmax(dim=-1).item())
            self.clean_correct = not bool(fooled[0])
            self._track(identity, margins[0], fooled[0])
            if self.use_cache:
                self._cache[identity.tobytes()] = (float(margins[0]), bool(fooled[0]))
        return {"clean_logits": self.clean_logits, "clean_margin": self.clean_margin,
                "clean_pred": self.clean_pred, "clean_correct": self.clean_correct}

    def evaluate(self, perms: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return results for exactly perms[:len(margins)].

        Validate the entire input before forwarding. Stop at the first uncached
        candidate that exceeds remaining NFE; later candidates are not returned,
        even if cached. Cache hits (including in-batch duplicates) cost zero.
        At exhaustion this may return empty float32/bool arrays. Solvers must
        slice candidates to the returned length and bound cache-only iterations.
        """
        perms = np.asarray(perms)
        if perms.ndim == 1:
            perms = perms[None, :]
        if perms.ndim != 2 or perms.shape[1] != self.num_patches:
            raise ValueError("perms must have shape (N,) or (B, N)")
        for perm in perms:
            validate_permutation(perm, self.num_patches, self.movable_region, self.max_hamming_k)
        perms = perms.astype(np.int64, copy=False)
        if self._started_at is None:
            self._started_at = time.perf_counter()
        pending, sources, pending_keys = [], [], {}
        for perm in perms:
            key = perm.tobytes()
            if self.use_cache and key in self._cache:
                sources.append((False, self._cache[key]))
            elif self.use_cache and key in pending_keys:
                sources.append((True, pending_keys[key]))
            else:
                if len(pending) >= self.remaining_queries:
                    break
                index = len(pending)
                pending_keys[key] = index
                pending.append(perm)
                sources.append((True, index))
        computed = []
        # Reconstruct in bounded chunks too, avoiding a full Q-image allocation.
        chunk_size = self.evaluator.eval_batch_size
        for start in range(0, len(pending), chunk_size):
            batch = np.stack(pending[start:start + chunk_size])
            images = self.patch_manager.reconstruct_from_patches(self.original_patches, batch)
            logits = self.evaluator.get_logits(images)
            margins, fooled = self.evaluator.compute_cw_margin(logits, self.true_label)
            for perm, margin, error in zip(batch, margins, fooled):
                value = (float(margin), bool(error))
                self.nfe_used += 1
                computed.append(value)
                if self.use_cache:
                    self._cache[perm.tobytes()] = value
                self._track(perm, *value)
            # Commit each successful chunk immediately: a later forward error
            # must not erase already consumed NFE or its discovered candidates.
        outputs = []
        for perm, (is_pending, source) in zip(perms, sources):
            value = computed[source] if is_pending else source
            outputs.append(value)
        return (np.asarray([m for m, _ in outputs], dtype=np.float32),
                np.asarray([f for _, f in outputs], dtype=bool))
