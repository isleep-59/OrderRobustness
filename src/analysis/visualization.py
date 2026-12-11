"""Four-panel diagnostics with measured predictions, never assumed outcomes."""

from collections.abc import Sequence
from pathlib import Path
import numpy as np
import torch
from src.data import PatchManager, imagenet_classes
from src.models import ModelEvaluator
from src.solvers.permutation_ops import (
    displaced_indices, hamming_distance, sample_random_derangement_k, validate_permutation,
)


def save_four_panel_figure(output_path, evaluator: ModelEvaluator, patch_manager: PatchManager,
                           original_patches: torch.Tensor, true_label: int,
                           searched_perm: np.ndarray, random_perm: np.ndarray | None = None,
                           class_names: Sequence[str] | None = None,
                           rng: np.random.Generator | None = None,
                           movable_region=None) -> dict:
    # Lazy import keeps CLI help and non-visual jobs free of matplotlib effects.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    n = patch_manager.num_patches
    searched_perm = validate_permutation(searched_perm, n)
    k = hamming_distance(searched_perm)
    rng = np.random.default_rng() if rng is None else rng
    if random_perm is None:
        random_perm = sample_random_derangement_k(n, k, rng, movable_region)
    random_perm = validate_permutation(random_perm, n)
    if hamming_distance(random_perm) != k:
        raise ValueError("random_perm must have the same displaced count as searched_perm")
    moved = displaced_indices(searched_perm)
    images = torch.cat([
        patch_manager.reconstruct_from_patches(original_patches, np.arange(n)),
        patch_manager.reconstruct_from_patches(original_patches, random_perm),
        patch_manager.mask_patches(original_patches, moved, fill_value=0.0),
        patch_manager.reconstruct_from_patches(original_patches, searched_perm)])
    logits = evaluator.get_logits(images)
    if class_names is None and logits.shape[1] == len(imagenet_classes):
        class_names = imagenet_classes
    probs, preds = logits.softmax(-1).max(-1)
    titles = ["(a) Original", "(b) Random k-Swap", "(c) Same-k Masked", "(d) Searched k-Swap"]
    borders = [[], displaced_indices(random_perm), moved, moved]
    colors = ["#388e3c", "#168aad", "#ed9b00", "#d32f2f"]
    panels = []
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.5), layout="constrained")
    try:
        for i, ax in enumerate(axes):
            pred, prob = int(preds[i].item()), float(probs[i].item())
            correct = pred == true_label
            name = class_names[pred] if class_names is not None and pred < len(class_names) else f"class {pred}"
            panels.append({"pred": pred, "top1_probability": prob, "correct": correct})
            ax.imshow(evaluator.denormalize(images[i]))
            for idx in borders[i]:
                row, col = divmod(int(idx), patch_manager.num_patches_per_dim)
                p = patch_manager.patch_size
                ax.add_patch(Rectangle((col * p - .5, row * p - .5), p, p,
                                       fill=False, edgecolor=colors[i], linewidth=.8))
            status = "Correct" if correct else "Misclassified"
            ax.set_title(f"{titles[i]}\n{name} · {prob:.1%}\n[{status}]", fontsize=10)
            ax.axis("off")
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=180, facecolor="white", bbox_inches="tight", pad_inches=0.15)
    finally:
        plt.close(fig)
    return {"output_path": str(path), "k": k, "panels": panels, "random_perm": random_perm.tolist()}
