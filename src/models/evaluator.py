"""Architecture-independent image evaluation with bounded forward batch size."""

import numpy as np
import torch
from torchvision.transforms.functional import to_pil_image
from src.utils.io_utils import configure_cache_env, resolve_device


def _square_size(value, name):
    if isinstance(value, (tuple, list)):
        if len(value) != 2 or value[0] != value[1]:
            raise ValueError(f"{name} must be square")
        value = value[0]
    if int(value) != value or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


class ModelEvaluator:
    def __init__(self, model_name: str = "deit_tiny_patch16_224", pretrained: bool = False,
                 device: str | None = None, model: torch.nn.Module | None = None,
                 eval_batch_size: int = 64, use_compile: bool = False,
                 image_size: int | None = None, patch_size: int | None = None,
                 **model_kwargs):
        """Accept a supplied model, or construct timm weights explicitly via pretrained.

        image_size defaults to model geometry/config; patch_size defaults to the
        embedding's patch size (16 for models without a patch embedding).
        An explicit patch_size changes the audit grid, not the model embedding.
        """
        if not isinstance(eval_batch_size, int) or eval_batch_size <= 0:
            raise ValueError("eval_batch_size must be a positive integer")
        configure_cache_env()
        import timm
        self.device = torch.device(resolve_device(device))
        self.eval_batch_size = eval_batch_size
        self.use_compile = use_compile
        if model is None:
            model = timm.create_model(model_name, pretrained=pretrained, **model_kwargs)
        elif model_kwargs:
            raise ValueError("model_kwargs only apply when creating a model")
        config = timm.data.resolve_model_data_config(model)
        patch_embed = getattr(model, "patch_embed", None)
        default_size = getattr(patch_embed, "img_size", config["input_size"][-2:])
        self.image_size = _square_size(default_size if image_size is None else image_size, "image_size")
        if image_size is not None and hasattr(model, "set_input_size"):
            model.set_input_size(img_size=self.image_size)
        self.patch_size = _square_size(
            getattr(patch_embed, "patch_size", 16) if patch_size is None else patch_size, "patch_size")
        if self.image_size % self.patch_size:
            raise ValueError("image_size must be divisible by the audit patch_size")
        self.model = model.to(self.device).eval()
        self._forward_model = torch.compile(self.model) if use_compile else self.model
        config["input_size"] = (config["input_size"][0], self.image_size, self.image_size)
        self.mean, self.std = tuple(config["mean"]), tuple(config["std"])
        self.transform = timm.data.create_transform(**config, is_training=False)

    @torch.inference_mode()
    def _get_logits(self, images: torch.Tensor, model: torch.nn.Module) -> torch.Tensor:
        if images.ndim == 3:
            images = images.unsqueeze(0)
        if images.ndim != 4:
            raise ValueError("images must have shape (B, C, H, W) or (C, H, W)")
        if len(images) == 0:
            return torch.empty((0, getattr(self.model, "num_classes", 0)), dtype=torch.float32, device=self.device)
        outputs = []
        for batch in images.split(self.eval_batch_size):
            logits = model(batch.to(self.device))
            if not isinstance(logits, torch.Tensor) or logits.ndim != 2 or len(logits) != len(batch):
                raise ValueError("Classifier must return a (B, num_classes) logits tensor")
            outputs.append(logits.float())
        return torch.cat(outputs, dim=0)

    def get_logits(self, images: torch.Tensor) -> torch.Tensor:
        return self._get_logits(images, self._forward_model)

    @staticmethod
    def compute_cw_margin(logits: torch.Tensor, true_label: int) -> tuple[np.ndarray, np.ndarray]:
        """Untargeted margin and exact argmax error, including zero-margin ties.

        Strictly positive margins imply errors. At a zero margin, argmax's
        class-index tie breaking determines the error, not the margin sign.
        """
        if logits.ndim != 2 or logits.shape[1] < 2 or not 0 <= true_label < logits.shape[1]:
            raise ValueError("Expected multiclass logits and an in-range true label")
        values = logits.detach().float()
        others = values.clone()
        others[:, true_label] = -torch.inf
        margins = others.amax(dim=1) - values[:, true_label]
        fooled = values.argmax(dim=1) != true_label
        return margins.cpu().numpy().astype(np.float32), fooled.cpu().numpy().astype(bool)

    def compute_patch_occlusion_importance(self, patches: torch.Tensor, patch_manager,
                                           true_label: int) -> np.ndarray:
        clean = patch_manager.reconstruct_from_patches(patches, np.arange(len(patches)))
        masked = [patch_manager.mask_patches(patches, [i]) for i in range(len(patches))]
        # One get_logits request; forward chunking still obeys eval_batch_size.
        logits = self.get_logits(torch.cat([clean, *masked]))
        return (logits[0, true_label] - logits[1:, true_label]).cpu().numpy().astype(np.float32)

    def denormalize(self, image_tensor: torch.Tensor):
        tensor = image_tensor.detach().cpu().clone()
        if tensor.ndim != 3 or tensor.shape[0] != len(self.mean):
            raise ValueError("Expected one CHW image with matching normalization channels")
        mean = tensor.new_tensor(self.mean)[:, None, None]
        std = tensor.new_tensor(self.std)[:, None, None]
        return to_pil_image((tensor * std + mean).clamp(0, 1))
