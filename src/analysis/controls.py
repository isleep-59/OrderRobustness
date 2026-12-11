"""Post-search controls. These forwards never consume the search budget."""

import numpy as np
import torch
from src.data import PatchManager
from src.models import ModelEvaluator, supports_token_drop, forward_with_token_drop
from src.solvers.permutation_ops import (
    displaced_indices, hamming_distance, sample_random_derangement_k, validate_permutation,
)


def _prediction(evaluator, logits, true_label, prefix):
    margins, fooled = evaluator.compute_cw_margin(logits, true_label)
    return {f"{prefix}_margin": float(margins[0]),
            f"{prefix}_pred": int(logits[0].argmax().item()),
            f"{prefix}_correct": not bool(fooled[0])}


def evaluate_same_k_controls(evaluator: ModelEvaluator, patch_manager: PatchManager,
                             original_patches: torch.Tensor, true_label: int,
                             perm: np.ndarray) -> dict:
    perm = validate_permutation(perm, patch_manager.num_patches)
    moved = displaced_indices(perm)
    masked = patch_manager.mask_patches(original_patches, moved, fill_value=0.0)
    result = _prediction(evaluator, evaluator.get_logits(masked), true_label, "same_k_mask")
    result.update(displaced_count=len(moved), displaced_indices=moved.tolist())
    if supports_token_drop(evaluator.model, patch_manager.num_patches):
        clean = patch_manager.reconstruct_from_patches(original_patches, np.arange(len(perm)))
        logits = forward_with_token_drop(evaluator, clean, moved, patch_manager.num_patches)
        result.update(_prediction(evaluator, logits, true_label, "same_k_drop"))
    else:
        result.update({f"same_k_drop_{key}": None for key in ("margin", "pred", "correct")})
    return result


def evaluate_transfer_pair(target_evaluator: ModelEvaluator, patch_manager: PatchManager,
                           original_patches: torch.Tensor, true_label: int,
                           source_perm: np.ndarray, movable_region: np.ndarray | None = None,
                           paired_trials: int = 10, rng: np.random.Generator | None = None) -> dict:
    source_perm = validate_permutation(source_perm, patch_manager.num_patches, movable_region)
    if not isinstance(paired_trials, (int, np.integer)) or paired_trials <= 0:
        raise ValueError("paired_trials must be a positive integer")
    rng = np.random.default_rng() if rng is None else rng
    n, k = len(source_perm), hamming_distance(source_perm)
    perms = np.stack([np.arange(n), source_perm] + [
        sample_random_derangement_k(n, k, rng, movable_region) for _ in range(paired_trials)])
    logits = []
    for batch in range(0, len(perms), target_evaluator.eval_batch_size):
        images = patch_manager.reconstruct_from_patches(
            original_patches, perms[batch:batch + target_evaluator.eval_batch_size])
        logits.append(target_evaluator.get_logits(images))
    logits = torch.cat(logits)
    margins, fooled = target_evaluator.compute_cw_margin(logits, true_label)
    probs = logits.softmax(-1)[:, true_label].cpu().numpy()
    paired_prob = float(probs[2:].mean())
    return {"clean_correct": not bool(fooled[0]), "clean_true_prob": float(probs[0]),
            "transfer_true_prob": float(probs[1]), "delta_true_prob": float(probs[0] - probs[1]),
            "transfer_margin": float(margins[1]), "transfer_fooled": bool(fooled[1]),
            "paired_random_fooled_rate": float(fooled[2:].mean()),
            "paired_random_mean_margin": float(margins[2:].mean()),
            "paired_random_mean_true_prob": paired_prob,
            "paired_delta_true_prob": float(probs[0]) - paired_prob}


def analyze_spatial_mechanisms(perm: np.ndarray, grid_size: int,
                               importance_scores: np.ndarray | None = None,
                               fg_indices: np.ndarray | None = None,
                               top_frac: float = 0.10) -> dict:
    if not isinstance(grid_size, (int, np.integer)) or grid_size <= 0:
        raise ValueError("grid_size must be a positive integer")
    perm = validate_permutation(perm, grid_size ** 2)
    n, moved = len(perm), displaced_indices(perm)
    coords = np.stack(np.divmod(np.arange(n), grid_size), axis=1)
    distances = np.linalg.norm(coords[moved] - coords[perm[moved]], axis=1)
    result = {"mean_jump_dist": float(distances.mean()) if len(moved) else 0.0,
              "max_jump_dist": float(distances.max()) if len(moved) else 0.0}
    if importance_scores is not None:
        scores = np.asarray(importance_scores)
        if scores.shape != (n,) or not np.isfinite(scores).all() or not 0 < top_frac <= 1:
            raise ValueError("Require finite importance_scores of shape (N,) and top_frac in (0, 1]")
        top_m = max(1, int(round(top_frac * n)))
        top = np.argsort(-scores, kind="stable")[:top_m]
        fraction = float(np.isin(moved, top).mean()) if len(moved) else 0.0
        result.update(top_importance_hit_fraction=fraction,
                      top_importance_enrichment=fraction / (top_m / n))
    if fg_indices is not None:
        from src.data import resolve_movable_region
        foreground = resolve_movable_region(n, "object_only", fg_indices)
        dest_fg, source_fg = np.isin(moved, foreground), np.isin(perm[moved], foreground)
        for key, mask in (("fg_to_fg", dest_fg & source_fg),
                          ("bg_to_bg", ~dest_fg & ~source_fg),
                          ("fg_bg_cross", dest_fg != source_fg)):
            result[f"{key}_count"] = int(mask.sum())
            result[f"{key}_fraction"] = float(mask.mean()) if len(moved) else 0.0
        result["fg_bg_cross"] = result["fg_bg_cross_fraction"]
    return result
