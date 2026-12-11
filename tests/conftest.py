"""All test filesystem effects stay in pytest tmp_path; all models run on CPU."""

from pathlib import Path
import socket
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest
import torch
from src.data import PatchManager
from src.models import ModelEvaluator, QueryBudgetEvaluator


@pytest.fixture(scope="session", autouse=True)
def small_cpu_workloads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.fixture(autouse=True)
def offline_sandbox(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for key in ("HF_HOME", "TORCH_HOME", "MPLCONFIGDIR"):
        monkeypatch.setenv(key, str(tmp_path / key.lower()))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")

    def network_forbidden(*args, **kwargs):
        raise AssertionError("Unit tests must not use the network")

    monkeypatch.setattr(socket.socket, "connect", network_forbidden)
    monkeypatch.setattr(socket, "create_connection", network_forbidden)


class PlantedModel(torch.nn.Module):
    """Either of two planted swaps flips class 0; slots 0..7 and 8..15 differ."""
    def __init__(self):
        super().__init__()
        self.num_classes = 2
        self.seen = []

    def forward(self, images):
        assert torch.is_inference_mode_enabled()
        slots = images[:, 0, ::2, ::2].reshape(len(images), 16)
        self.seen.extend(slots.detach().cpu().numpy().copy())
        flip = ((slots[:, 0] == 1) & (slots[:, 1] == 0)) | ((slots[:, 8] == 9) & (slots[:, 9] == 8))
        return torch.stack((torch.ones_like(slots[:, 0]), flip.float() * 2), dim=1)


@pytest.fixture
def make_budget():
    def make(max_queries=31, max_k=8, region=None, use_cache=False):
        manager = PatchManager(image_size=8, patch_size=2)
        patches = torch.arange(16, dtype=torch.float32)[:, None, None, None].expand(16, 1, 2, 2).clone()
        evaluator = ModelEvaluator(model=PlantedModel(), image_size=8, patch_size=2,
                                   device="cpu", eval_batch_size=7)
        return QueryBudgetEvaluator(evaluator, manager, patches, 0, max_queries,
                                    movable_region=region, max_hamming_k=max_k, use_cache=use_cache)
    return make
