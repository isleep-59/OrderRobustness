import numpy as np
import pytest
import torch
from timm.models.vision_transformer import VisionTransformer

from src.data import PatchManager
from src.models import ModelEvaluator, supports_token_drop, forward_with_token_drop
from src.solvers.permutation_ops import cycles_to_permutation


def test_budget_truncates_mid_batch_and_counts_actual_forwards(make_budget):
    budget = make_budget(max_queries=3)
    clean = budget.evaluate_clean()
    assert clean["clean_correct"] and budget.nfe_used == 0
    assert len(budget.evaluator.model.seen) == 1
    budget.evaluate_clean()
    assert len(budget.evaluator.model.seen) == 1
    perms = np.stack([cycles_to_permutation(16, [(0, i)]) for i in range(1, 7)])
    margins, fooled = budget.evaluate(perms)
    assert len(margins) == len(fooled) == 3
    assert margins.dtype == np.float32 and fooled.dtype == bool
    assert budget.nfe_used == 3 and budget.remaining_queries == 0
    assert len(budget.evaluator.model.seen) == 4
    assert len(budget.evaluate(perms)[0]) == 0
    assert budget.best_fooled_k == 2 and budget.best_margin == 1
    assert budget.wall_time_sec > 0
    assert budget.convergence_trace == [(0, -1.0), (1, 1.0)]


def test_cache_deduplicates_within_and_across_batches(make_budget):
    budget = make_budget(max_queries=2, use_cache=True)
    budget.evaluate_clean()
    a, b, c = [cycles_to_permutation(16, [(0, i)]) for i in (1, 2, 3)]
    margins, fooled = budget.evaluate(np.stack([a, a, b, b, c, a]))
    assert len(margins) == 4 and budget.nfe_used == 2
    np.testing.assert_array_equal(margins, [1, 1, -1, -1])
    assert len(budget.evaluate(np.stack([a, np.arange(16), b]))[0]) == 3
    assert len(budget.evaluate(np.stack([a, c, b]))[0]) == 1
    assert budget.nfe_used == 2 and len(budget.evaluator.model.seen) == 3


def test_cache_disabled_charges_duplicates(make_budget):
    budget = make_budget(max_queries=3)
    budget.evaluate_clean()
    assert len(budget.evaluate(np.tile(np.arange(16), (7, 1)))[0]) == 3
    assert budget.nfe_used == 3 and len(budget.evaluator.model.seen) == 4


@pytest.mark.parametrize("bad", [np.zeros(16, dtype=int), np.arange(16, dtype=float),
                                 cycles_to_permutation(16, [(0, 1)]),
                                 cycles_to_permutation(16, [(8, 9), (10, 11), (12, 13)])])
def test_all_candidates_validated_before_any_forward(make_budget, bad):
    budget = make_budget(max_queries=1, max_k=4, region=np.arange(8, 16))
    with pytest.raises(ValueError):
        budget.evaluate(np.stack([np.arange(16), bad]))
    assert budget.nfe_used == 0 and len(budget.evaluator.model.seen) == 0


def test_problem_b_tracks_radius_before_margin(make_budget):
    budget = make_budget(max_queries=5)
    # Exercise tracking through real model forwards with a stronger large-radius flip.
    class GradedFlip(torch.nn.Module):
        def forward(self, images):
            slots = images[:, 0, ::2, ::2].reshape(len(images), 16)
            flip = (slots[:, 0] == 1) & (slots[:, 1] == 0)
            extra = (slots[:, 8] == 9) & (slots[:, 9] == 8)
            other = flip.float() * (2 + extra.float())
            return torch.stack((torch.ones_like(other), other), dim=1)
    budget.evaluator.model = budget.evaluator._forward_model = GradedFlip()
    budget.evaluate_clean()
    large = cycles_to_permutation(16, [(0, 1), (8, 9)])
    small = cycles_to_permutation(16, [(0, 1)])
    budget.evaluate(np.stack([large, small]))
    assert budget.best_margin == 2 and budget.best_fooled_margin == 1
    assert budget.best_fooled_k == 2
    np.testing.assert_array_equal(budget.best_perm, large)
    np.testing.assert_array_equal(budget.best_fooled_perm, small)
    assert all(a[1] < b[1] for a, b in zip(budget.convergence_trace, budget.convergence_trace[1:]))


def test_problem_b_equal_radius_margin_tie_break(make_budget):
    budget = make_budget()
    class TwoSwaps(torch.nn.Module):
        def forward(self, images):
            slots = images[:, 0, ::2, ::2].reshape(len(images), 16)
            value = (slots[:, 0] == 1).float() * 2 + (slots[:, 8] == 9).float() * 3
            return torch.stack((torch.ones_like(value), value), dim=1)
    budget.evaluator.model = budget.evaluator._forward_model = TwoSwaps()
    budget.evaluate_clean()
    a, b = cycles_to_permutation(16, [(0, 1)]), cycles_to_permutation(16, [(8, 9)])
    budget.evaluate(np.stack([a, b, a]))
    assert budget.best_fooled_k == 2 and budget.best_fooled_margin == 2
    np.testing.assert_array_equal(budget.best_fooled_perm, b)


def test_cw_margin_and_argmax_with_and_without_ties():
    logits = torch.tensor([[3., 1., 0.], [-2., 4., 1.], [1., 1., 0.]])
    margins, fooled = ModelEvaluator.compute_cw_margin(logits, 0)
    np.testing.assert_array_equal(margins, [-2, 6, 0])
    np.testing.assert_array_equal(fooled, [False, True, False])
    tie_margin, tie_error = ModelEvaluator.compute_cw_margin(logits[2:], 1)
    assert tie_margin[0] == 0 and tie_error[0]
    generator = torch.Generator().manual_seed(4)
    logits = torch.randn((100, 10), generator=generator)
    margins, fooled = ModelEvaluator.compute_cw_margin(logits, 5)
    np.testing.assert_array_equal(margins > 0, fooled)


@pytest.mark.parametrize("registers,no_embed_class", [(0, False), (2, False), (2, True)])
def test_token_drop_preserves_all_prefix_tokens(registers, no_embed_class):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = VisionTransformer(img_size=32, patch_size=8, embed_dim=32, depth=2,
                                  num_heads=4, num_classes=10, reg_tokens=registers,
                                  no_embed_class=no_embed_class)
    evaluator = ModelEvaluator(model=model, device="cpu", eval_batch_size=2)
    assert evaluator.patch_size == 8 and evaluator.image_size == 32
    assert supports_token_drop(model, 16) and not supports_token_drop(model, 15)
    images = torch.ones((3, 3, 32, 32))
    before, after = [], []
    h1 = model.patch_drop.register_forward_pre_hook(lambda m, a: before.append(a[0].clone()))
    h2 = model.blocks[0].register_forward_pre_hook(lambda m, a: after.append(a[0].clone()))
    try:
        logits = forward_with_token_drop(evaluator, images, [0, 3, 7], 16)
        assert logits.shape == (3, 10) and logits.dtype == torch.float32
        for original, dropped in zip(before, after):
            prefix = model.num_prefix_tokens
            assert original.shape[1] == prefix + 16
            assert dropped.shape[1] == prefix + 13
            keep = [i for i in range(prefix + 16) if i not in [prefix, prefix + 3, prefix + 7]]
            torch.testing.assert_close(dropped, original[:, keep])
            torch.testing.assert_close(dropped[:, :prefix], original[:, :prefix])
        assert len(model.patch_drop._forward_pre_hooks) == 1
        torch.testing.assert_close(forward_with_token_drop(evaluator, images, [], 16), evaluator.get_logits(images))
        assert after[-1].shape[1] == model.num_prefix_tokens + 16
    finally:
        h1.remove()
        h2.remove()


def test_token_hook_removed_on_forward_failure():
    model = VisionTransformer(img_size=32, patch_size=8, embed_dim=32, depth=2, num_heads=4, num_classes=10)
    evaluator = ModelEvaluator(model=model, device="cpu")
    def fail(*args):
        raise RuntimeError("planted forward failure")
    hook = model.blocks[0].register_forward_pre_hook(fail)
    try:
        with pytest.raises(RuntimeError, match="planted"):
            forward_with_token_drop(evaluator, torch.zeros(1, 3, 32, 32), [1], 16)
        assert len(model.patch_drop._forward_pre_hooks) == 0
    finally:
        hook.remove()
    assert evaluator.get_logits(torch.zeros(1, 3, 32, 32)).shape == (1, 10)


def test_convnet_token_drop_rejected():
    model = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3), torch.nn.AdaptiveAvgPool2d(1),
                                torch.nn.Flatten(), torch.nn.Linear(4, 10))
    evaluator = ModelEvaluator(model=model, device="cpu", image_size=32, patch_size=8)
    assert not supports_token_drop(model, 16)
    with pytest.raises(TypeError):
        forward_with_token_drop(evaluator, torch.zeros(1, 3, 32, 32), [1, 2], 16)


def test_chunking_occlusion_and_denormalize():
    class SumModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.batch_sizes = []
        def forward(self, images):
            assert torch.is_inference_mode_enabled()
            self.batch_sizes.append(len(images))
            values = images.sum(dim=(1, 2, 3))
            return torch.stack((values, -values), dim=1).double()
    model = SumModel()
    evaluator = ModelEvaluator(model=model, image_size=8, patch_size=2, device="cpu", eval_batch_size=3)
    manager = PatchManager(image_size=8, patch_size=2)
    patches = torch.arange(16, dtype=torch.float32)[:, None, None, None].expand(16, 3, 2, 2).clone()
    scores = evaluator.compute_patch_occlusion_importance(patches, manager, 0)
    np.testing.assert_array_equal(scores, np.arange(16) * 12)
    assert sum(model.batch_sizes) == 17 and max(model.batch_sizes) == 3
    image = torch.zeros(3, 8, 8)
    saved = image.clone()
    pil = evaluator.denormalize(image)
    assert pil.size == (8, 8)
    torch.testing.assert_close(image, saved)
    logits = evaluator.get_logits(image)
    assert logits.dtype == torch.float32 and logits.device.type == "cpu"


def test_timm_creation_configures_cache_first(monkeypatch, tmp_path):
    import timm
    import src.models.evaluator as module
    events = []
    monkeypatch.setattr(module, "configure_cache_env", lambda: events.append("cache"))
    def create(name, **kwargs):
        events.append((name, kwargs))
        return torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3 * 32 * 32, 10))
    monkeypatch.setattr(timm, "create_model", create)
    evaluator = ModelEvaluator(device="cpu", image_size=32, patch_size=8)
    assert events == ["cache", ("deit_tiny_patch16_224", {"pretrained": False})]
    assert evaluator.get_logits(torch.ones(2, 3, 32, 32)).shape == (2, 10)


def test_budget_retains_completed_chunks_if_later_forward_fails(make_budget, monkeypatch):
    budget = make_budget(max_queries=10)
    budget.evaluate_clean()
    original = budget.evaluator.get_logits
    calls = 0
    def fail_second_chunk(images):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("later chunk failed")
        return original(images)
    monkeypatch.setattr(budget.evaluator, "get_logits", fail_second_chunk)
    with pytest.raises(RuntimeError, match="later chunk"):
        budget.evaluate(np.tile(cycles_to_permutation(16, [(0, 1)]), (10, 1)))
    assert budget.nfe_used == 7 and budget.remaining_queries == 3
    assert budget.best_fooled_k == 2 and budget.best_margin == 1


def test_distilled_vit_keeps_cls_and_distillation_prefix():
    from timm.models.deit import VisionTransformerDistilled
    model = VisionTransformerDistilled(img_size=32, patch_size=8, embed_dim=32, depth=2,
                                       num_heads=4, num_classes=10)
    evaluator = ModelEvaluator(model=model, device="cpu")
    assert model.num_prefix_tokens == 2 and supports_token_drop(model, 16)
    observed = []
    hook = model.blocks[0].register_forward_pre_hook(lambda m, a: observed.append(a[0].shape[1]))
    try:
        assert forward_with_token_drop(evaluator, torch.zeros(1, 3, 32, 32), [0, 1], 16).shape == (1, 10)
        assert observed == [2 + 16 - 2]
    finally:
        hook.remove()
