from __future__ import annotations

import pytest
import torch
from torch import nn

from flowtaxi.ml.network import ConditionalVectorFieldMLP
from flowtaxi.ml.vector_field import (
    FlowMatchingBatch,
    _call_vector_field,
    _validate_training_inputs,
    flow_matching_loss,
    sample_flow_matching_batch,
)


class NonTensorModel(nn.Module):
    def forward(
        self,
        x_t: torch.Tensor,
        _t: torch.Tensor,
        _condition: torch.Tensor,
    ) -> str:
        _ = x_t
        return "invalid"


class MismatchedShapeModel(nn.Module):
    def forward(
        self,
        x_t: torch.Tensor,
        _t: torch.Tensor,
        _condition: torch.Tensor,
    ) -> torch.Tensor:
        return torch.zeros((x_t.shape[0], x_t.shape[1] + 1), device=x_t.device, dtype=x_t.dtype)


def test_sample_flow_matching_batch_shapes_and_values() -> None:
    """Test shape correctness, tensor properties, and linear interpolation arithmetic."""
    batch_size = 16
    data_dim = 2
    cond_dim = 2

    x_1 = torch.randn((batch_size, data_dim), dtype=torch.float32)
    condition = torch.randn((batch_size, cond_dim), dtype=torch.float32)

    batch = sample_flow_matching_batch(x_1, condition)

    assert isinstance(batch, FlowMatchingBatch)
    assert batch.x_t.shape == (batch_size, data_dim)
    assert batch.t.shape == (batch_size, 1)
    assert batch.x_0.shape == (batch_size, data_dim)
    assert batch.x_1.shape == (batch_size, data_dim)
    assert batch.target_velocity.shape == (batch_size, data_dim)
    assert batch.condition.shape == (batch_size, cond_dim)

    # Check finite values
    assert torch.isfinite(batch.x_t).all()
    assert torch.isfinite(batch.t).all()
    assert torch.isfinite(batch.target_velocity).all()

    # Check t is in [0, 1]
    assert (batch.t >= 0.0).all() and (batch.t <= 1.0).all()

    # Check arithmetic relations
    expected_x_t = (1.0 - batch.t) * batch.x_0 + batch.t * batch.x_1
    assert torch.allclose(batch.x_t, expected_x_t, atol=1e-6)

    expected_velocity = batch.x_1 - batch.x_0
    assert torch.allclose(batch.target_velocity, expected_velocity, atol=1e-6)


def test_sample_flow_matching_batch_generator_reproducibility() -> None:
    """Test deterministic batch sampling using a PyTorch Generator seed."""
    x_1 = torch.randn((8, 2), dtype=torch.float32)
    condition = torch.randn((8, 2), dtype=torch.float32)

    gen1 = torch.Generator().manual_seed(12345)
    gen2 = torch.Generator().manual_seed(12345)

    batch1 = sample_flow_matching_batch(x_1, condition, generator=gen1)
    batch2 = sample_flow_matching_batch(x_1, condition, generator=gen2)

    assert torch.equal(batch1.x_0, batch2.x_0)
    assert torch.equal(batch1.t, batch2.t)
    assert torch.equal(batch1.x_t, batch2.x_t)
    assert torch.equal(batch1.target_velocity, batch2.target_velocity)


def test_validate_training_inputs_errors() -> None:
    """Test input validation exceptions for non-floating-point and mismatched shapes."""
    valid_x_1 = torch.randn((8, 2), dtype=torch.float32)
    valid_cond = torch.randn((8, 2), dtype=torch.float32)

    # Invalid x_1 dimensions
    with pytest.raises(ValueError, match="Expected x_1 shape \\(batch, data_dim\\)"):
        _validate_training_inputs(torch.randn((8,)), valid_cond)

    # Invalid condition dimensions
    with pytest.raises(ValueError, match="Expected condition shape \\(batch, condition_dim\\)"):
        _validate_training_inputs(valid_x_1, torch.randn((8, 2, 2)))

    # Batch size mismatch
    with pytest.raises(ValueError, match="must have the same batch size"):
        _validate_training_inputs(valid_x_1, torch.randn((4, 2)))

    # Non-floating-point x_1
    with pytest.raises(TypeError, match="x_1 must be a floating-point tensor"):
        _validate_training_inputs(torch.randint(0, 10, (8, 2)), valid_cond)

    # Non-floating-point condition
    with pytest.raises(TypeError, match="condition must be a floating-point tensor"):
        _validate_training_inputs(valid_x_1, torch.randint(0, 10, (8, 2)))


def test_call_vector_field_errors() -> None:
    """Test model return type and output shape validation."""
    x_t = torch.randn((4, 2))
    t = torch.rand((4, 1))
    condition = torch.randn((4, 2))

    non_tensor_model = NonTensorModel()
    with pytest.raises(TypeError, match=r"Vector field model must return a torch\.Tensor"):
        _call_vector_field(non_tensor_model, x_t, t, condition)

    mismatched_model = MismatchedShapeModel()
    with pytest.raises(ValueError, match="does not match x_t shape"):
        _call_vector_field(mismatched_model, x_t, t, condition)


def test_flow_matching_loss_computation() -> None:
    """Test flow matching loss computation with various reductions and generator seeds."""
    model = ConditionalVectorFieldMLP(
        data_dim=2,
        condition_dim=2,
        hour_emb_dim=16,
        time_emb_dim=32,
        hidden_dim=32,
        num_residual_blocks=1,
    )

    batch_size = 8
    x_1 = torch.randn((batch_size, 2))
    condition = torch.randn((batch_size, 2))

    # Mean reduction
    loss_mean = flow_matching_loss(model, x_1, condition, reduction="mean")
    assert loss_mean.ndim == 0
    assert torch.isfinite(loss_mean)
    assert loss_mean >= 0.0

    # None reduction
    loss_none = flow_matching_loss(model, x_1, condition, reduction="none")
    assert loss_none.shape == (batch_size, 2)
    assert torch.isfinite(loss_none).all()

    # Sum reduction
    loss_sum = flow_matching_loss(model, x_1, condition, reduction="sum")
    assert loss_sum.ndim == 0
    assert torch.isfinite(loss_sum)

    # Seed reproducibility
    gen1 = torch.Generator().manual_seed(42)
    gen2 = torch.Generator().manual_seed(42)
    loss1 = flow_matching_loss(model, x_1, condition, generator=gen1)
    loss2 = flow_matching_loss(model, x_1, condition, generator=gen2)
    assert torch.equal(loss1, loss2)
