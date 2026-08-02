from __future__ import annotations

import torch
from torch import nn

from flowtaxi.ml.conditioning import encode_hour
from flowtaxi.ml.ode_solver import SolverName, solve_flow_ode


@torch.inference_mode()
def sample_trajectory(
    model: nn.Module,
    *,
    target_hour: int,
    n_samples: int,
    steps: int,
    solver: SolverName | str,
    device: torch.device,
    data_dim: int = 2,
    seed: int | None = None,
    trajectory_stride: int = 1,
) -> torch.Tensor:
    """Generate a normalized-coordinate trajectory for one target hour."""
    condition = encode_hour(
        target_hour,
        n=n_samples,
        device=device,
        dtype=torch.float32,
    )

    return solve_flow_ode(
        model,
        n_samples=n_samples,
        data_dim=data_dim,
        condition=condition,
        steps=steps,
        solver=solver,
        device=device,
        seed=seed,
        trajectory_stride=trajectory_stride,
    )


@torch.inference_mode()
def sample_final_points(
    model: nn.Module,
    *,
    target_hour: int,
    n_samples: int,
    steps: int,
    solver: SolverName | str,
    device: torch.device,
    data_dim: int = 2,
    seed: int | None = None,
) -> torch.Tensor:
    """Generate final normalized samples at t=1."""
    trajectory = sample_trajectory(
        model,
        target_hour=target_hour,
        n_samples=n_samples,
        steps=steps,
        solver=solver,
        device=device,
        data_dim=data_dim,
        seed=seed,
        trajectory_stride=steps,
    )
    return trajectory[-1]
