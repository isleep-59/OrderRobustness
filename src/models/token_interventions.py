"""Temporary post-position-embedding token removal for compatible timm ViTs."""

import torch


def supports_token_drop(model: torch.nn.Module, num_patches: int) -> bool:
    pos = getattr(model, "pos_embed", None)
    prefix = getattr(model, "num_prefix_tokens", None)
    patch_embed = getattr(model, "patch_embed", None)
    if (not isinstance(pos, torch.Tensor) or pos.ndim != 3 or prefix is None
            or not isinstance(getattr(model, "patch_drop", None), torch.nn.Module)
            or not hasattr(model, "blocks") or not hasattr(model, "_pos_embed")):
        return False
    positional_prefix = 0 if getattr(model, "no_embed_class", False) else prefix
    return (pos.shape[1] - positional_prefix == num_patches
            and getattr(patch_embed, "num_patches", num_patches) == num_patches)


def forward_with_token_drop(evaluator, images: torch.Tensor, drop_patch_indices,
                            num_patches: int) -> torch.Tensor:
    """Keep prefix tokens and remove spatial tokens after position addition.

    The hook is removed even if forward raises. Calls with removal use the
    eager model so torch.compile cannot capture or bypass a temporary hook.
    Like other temporary model hooks, this API is not for concurrent forwards
    on the same model instance.
    """
    model = evaluator.model
    if not supports_token_drop(model, num_patches):
        raise TypeError("Token drop requires a matching ViT/DeiT spatial token sequence")
    drop = torch.as_tensor(drop_patch_indices)
    if drop.ndim != 1 or (drop.numel() and (drop.dtype == torch.bool or drop.is_floating_point() or drop.is_complex())):
        raise ValueError("drop_patch_indices must be a 1D integer array")
    drop = drop.long()
    if torch.any(drop < 0) or torch.any(drop >= num_patches):
        raise ValueError("drop patch index out of range")
    if not drop.numel():
        return evaluator.get_logits(images)
    prefix = model.num_prefix_tokens

    def remove_tokens(module, args):
        tokens = args[0]
        if tokens.ndim != 3 or tokens.shape[1] != prefix + num_patches:
            raise ValueError("Unexpected sequence length at patch_drop")
        keep = torch.ones(tokens.shape[1], dtype=torch.bool, device=tokens.device)
        keep[drop.to(tokens.device) + prefix] = False
        return (tokens[:, keep], *args[1:])

    hook = model.patch_drop.register_forward_pre_hook(remove_tokens)
    try:
        return evaluator._get_logits(images, model)
    finally:
        hook.remove()
