from __future__ import annotations

from typing import cast

import pytest
import torch
from torch import nn

from flowtaxi.ml.ema import ExponentialMovingAverage


class SimpleModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(2, 2, bias=True)
        self.register_buffer("step_count", torch.tensor(0, dtype=torch.long))


class OtherModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.other = nn.Linear(2, 2)


def test_ema_initialization_and_invalid_decay() -> None:
    model = SimpleModel()
    ema = ExponentialMovingAverage(model, decay=0.99)
    ema_module = cast(SimpleModel, ema.module)

    assert ema.decay == 0.99
    assert not ema_module.training
    for p in ema_module.parameters():
        assert not p.requires_grad

    with pytest.raises(ValueError, match="EMA decay must be in the open interval"):
        ExponentialMovingAverage(model, decay=0.0)

    with pytest.raises(ValueError, match="EMA decay must be in the open interval"):
        ExponentialMovingAverage(model, decay=1.0)


def test_ema_update_parameter_math() -> None:
    model = SimpleModel()

    # Fixed initial weights
    with torch.no_grad():
        model.fc.weight.fill_(1.0)
        model.fc.bias.fill_(1.0)

    ema = ExponentialMovingAverage(model, decay=0.9)
    ema_module = cast(SimpleModel, ema.module)

    # Change source model weights
    with torch.no_grad():
        model.fc.weight.fill_(3.0)
        model.fc.bias.fill_(3.0)
        cast(torch.Tensor, model.step_count).add_(1)

    # Update EMA
    ema.update(model)

    # Expected EMA weight: 0.9 * 1.0 + 0.1 * 3.0 = 1.2
    expected_weight = torch.full((2, 2), 1.2, dtype=torch.float32)
    assert torch.allclose(ema_module.fc.weight, expected_weight, atol=1e-5)
    assert torch.allclose(ema_module.fc.bias, torch.tensor([1.2, 1.2]), atol=1e-5)
    # Buffer copied directly
    assert cast(torch.Tensor, ema_module.step_count).item() == 1


def test_ema_to_device_and_state_dict() -> None:
    model = SimpleModel()
    ema = ExponentialMovingAverage(model, decay=0.95)

    ema.to(torch.device("cpu"))

    sd = ema.state_dict()
    assert "fc.weight" in sd
    assert "step_count" in sd

    # Test load_state_dict
    ema.load_state_dict(sd)

    # Test copy_to
    target_model = SimpleModel()
    ema.copy_to(target_model)
    ema_module = cast(SimpleModel, ema.module)
    assert torch.equal(target_model.fc.weight, ema_module.fc.weight)


def test_ema_mismatched_model_parameters() -> None:
    model = SimpleModel()
    ema = ExponentialMovingAverage(model, decay=0.99)
    other = OtherModel()

    with pytest.raises(ValueError, match="EMA model parameters do not match"):
        ema.update(other)
