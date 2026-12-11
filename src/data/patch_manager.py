"""Pixel-preserving patch splitting, gathering, and masking."""

import math
import torch
from torchvision import transforms


class PatchManager:
    def __init__(self, transform=None, image_size: int = 224, patch_size: int = 16):
        if (not isinstance(image_size, int) or not isinstance(patch_size, int)
                or image_size <= 0 or patch_size <= 0 or image_size % patch_size):
            raise ValueError("image_size must be positive and divisible by positive patch_size")
        self.image_size = image_size
        self.patch_size = patch_size
        self.num_patches_per_dim = image_size // patch_size
        self.num_patches = self.num_patches_per_dim ** 2
        self.transform = transform if transform is not None else transforms.Compose([
            transforms.Resize(math.floor(image_size / 0.875),
                              interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])

    def preprocess_image(self, image_pil) -> torch.Tensor:
        image = self.transform(image_pil.convert("RGB"))
        self._validate_image(image)
        return image

    def _validate_image(self, image):
        if not isinstance(image, torch.Tensor) or image.ndim != 3 or tuple(image.shape[-2:]) != (self.image_size, self.image_size):
            raise ValueError(f"Expected a (C, {self.image_size}, {self.image_size}) tensor")

    def _validate_patches(self, patches):
        if patches.ndim != 4 or patches.shape[0] != self.num_patches or tuple(patches.shape[-2:]) != (self.patch_size, self.patch_size):
            raise ValueError("Expected patches shaped (N, C, patch_size, patch_size)")

    def tensor_to_patches(self, img_tensor: torch.Tensor) -> torch.Tensor:
        self._validate_image(img_tensor)
        c, g, p = img_tensor.shape[0], self.num_patches_per_dim, self.patch_size
        return img_tensor.reshape(c, g, p, g, p).permute(1, 3, 0, 2, 4).reshape(self.num_patches, c, p, p)

    def image_to_patches(self, image_pil) -> torch.Tensor:
        return self.tensor_to_patches(self.preprocess_image(image_pil))

    def reconstruct_from_patches(self, patches: torch.Tensor, permutation) -> torch.Tensor:
        """Gather original patch permutation[b, i] into destination i; always BCHW."""
        self._validate_patches(patches)
        indices = torch.as_tensor(permutation, device=patches.device)
        if indices.dtype == torch.bool or indices.is_floating_point() or indices.is_complex():
            raise ValueError("permutation must contain integers")
        indices = indices.long()
        if indices.ndim == 1:
            indices = indices.unsqueeze(0)
        if indices.ndim != 2 or indices.shape[1] != self.num_patches:
            raise ValueError("permutation must have shape (N,) or (B, N)")
        # Full bijection/region validation is owned by QueryBudgetEvaluator.
        if torch.any(indices < 0) or torch.any(indices >= self.num_patches):
            raise ValueError("patch index out of range")
        b, c, g, p = indices.shape[0], patches.shape[1], self.num_patches_per_dim, self.patch_size
        return patches[indices].reshape(b, g, g, c, p, p).permute(0, 3, 1, 4, 2, 5).reshape(b, c, self.image_size, self.image_size)

    def mask_patches(self, patches: torch.Tensor, mask_indices,
                     fill_value: float | torch.Tensor = 0.0) -> torch.Tensor:
        self._validate_patches(patches)
        indices = torch.as_tensor(mask_indices, device=patches.device)
        if indices.ndim != 1 or (indices.numel() and (indices.dtype == torch.bool or indices.is_floating_point() or indices.is_complex())):
            raise ValueError("mask_indices must be a 1D integer array")
        indices = indices.long()
        if torch.any(indices < 0) or torch.any(indices >= self.num_patches):
            raise ValueError("mask index out of range")
        result = patches.clone()
        fill = torch.as_tensor(fill_value, device=patches.device, dtype=patches.dtype)
        if fill.ndim == 1 and fill.shape[0] == patches.shape[1]:
            fill = fill[:, None, None]
        result[indices] = fill
        return self.reconstruct_from_patches(result, torch.arange(self.num_patches, device=patches.device))
