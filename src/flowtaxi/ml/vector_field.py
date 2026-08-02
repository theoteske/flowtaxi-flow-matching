from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class FlowMatchingBatch:
    """Random variables used in the conditional flow matching objective."""

    x_t: torch.Tensor
    t: torch.Tensor
    x_0: torch.Tensor
    x_1: torch.Tensor
    target_velocity: torch.Tensor
    condition: torch.Tensor


def _validate_training_inputs(x_1: torch.Tensor, condition: torch.Tensor) -> None:
    if x_1.ndim != 2:
        raise ValueError(f"Expected x_1 shape (batch, data_dim), got {tuple(x_1.shape)}")
    if condition.ndim != 2:
        raise ValueError(
            f"Expected condition shape (batch, condition_dim), got {tuple(condition.shape)}"
        )
    if x_1.shape[0] != condition.shape[0]:
        raise ValueError("x_1 and condition must have the same batch size.")
    if not torch.is_floating_point(x_1):
        raise TypeError("x_1 must be a floating-point tensor.")
    if not torch.is_floating_point(condition):
        raise TypeError("condition must be a floating-point tensor.")


def sample_flow_matching_batch(
    x_1: torch.Tensor,
    condition: torch.Tensor,
    *,
    generator: torch.Generator | None = None,
) -> FlowMatchingBatch:
    """Sample x_0, t, x_t, and target velocity for linear flow matching."""
    _validate_training_inputs(x_1, condition)

    x_0 = torch.randn(
        x_1.shape,
        generator=generator,
        device=x_1.device,
        dtype=x_1.dtype,
    )
    t = torch.rand(
        (x_1.shape[0], 1),
        generator=generator,
        device=x_1.device,
        dtype=x_1.dtype,
    )

    x_t = (1.0 - t) * x_0 + t * x_1
    target_velocity = x_1 - x_0

    return FlowMatchingBatch(
        x_t=x_t,
        t=t,
        x_0=x_0,
        x_1=x_1,
        target_velocity=target_velocity,
        condition=condition,
    )


def _call_vector_field(
    model: nn.Module,
    x_t: torch.Tensor,
    t: torch.Tensor,
    condition: torch.Tensor,
) -> torch.Tensor:
    output = model(x_t, t, condition)

    if not isinstance(output, torch.Tensor):
        raise TypeError("Vector field model must return a torch.Tensor.")

    if output.shape != x_t.shape:
        raise ValueError(
            f"Vector field output shape {tuple(output.shape)} does not match "
            f"x_t shape {tuple(x_t.shape)}."
        )

    return output


def flow_matching_loss(
    model: nn.Module,
    x_1: torch.Tensor,
    condition: torch.Tensor,
    *,
    generator: torch.Generator | None = None,
    reduction: Literal["mean", "sum", "none"] = "mean",
) -> torch.Tensor:
    """Compute the conditional flow matching MSE loss."""
    batch = sample_flow_matching_batch(x_1, condition, generator=generator)
    predicted_velocity = _call_vector_field(model, batch.x_t, batch.t, batch.condition)
    return F.mse_loss(predicted_velocity, batch.target_velocity, reduction=reduction)
