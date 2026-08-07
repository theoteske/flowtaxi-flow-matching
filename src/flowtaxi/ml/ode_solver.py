from __future__ import annotations

from enum import StrEnum

import torch
from torch import nn


class SolverName(StrEnum):
    EULER = "euler"
    MIDPOINT = "midpoint"
    RK4 = "rk4"


def _time_tensor(x: torch.Tensor, t_value: float) -> torch.Tensor:
    return torch.full(
        (x.shape[0], 1),
        fill_value=t_value,
        dtype=x.dtype,
        device=x.device,
    )


def _velocity(
    model: nn.Module,
    x: torch.Tensor,
    t: torch.Tensor,
    condition: torch.Tensor,
    cond_emb: torch.Tensor | None = None,
) -> torch.Tensor:
    if cond_emb is not None:
        try:
            output = model(x, t, condition, cond_emb=cond_emb)
        except TypeError:
            output = model(x, t, condition)
    else:
        output = model(x, t, condition)

    if not isinstance(output, torch.Tensor):
        raise TypeError("Vector field model must return a torch.Tensor.")

    if output.shape != x.shape:
        raise ValueError(
            f"Vector field output shape {tuple(output.shape)} != x shape {tuple(x.shape)}"
        )

    return output


def _euler_step(
    model: nn.Module,
    x: torch.Tensor,
    t: float,
    dt: float,
    condition: torch.Tensor,
    cond_emb: torch.Tensor | None = None,
) -> torch.Tensor:
    return x + dt * _velocity(model, x, _time_tensor(x, t), condition, cond_emb=cond_emb)


def _midpoint_step(
    model: nn.Module,
    x: torch.Tensor,
    t: float,
    dt: float,
    condition: torch.Tensor,
    cond_emb: torch.Tensor | None = None,
) -> torch.Tensor:
    k1 = _velocity(model, x, _time_tensor(x, t), condition, cond_emb=cond_emb)
    x_mid = x + 0.5 * dt * k1
    k2 = _velocity(model, x_mid, _time_tensor(x, t + 0.5 * dt), condition, cond_emb=cond_emb)
    return x + dt * k2


def _rk4_step(
    model: nn.Module,
    x: torch.Tensor,
    t: float,
    dt: float,
    condition: torch.Tensor,
    cond_emb: torch.Tensor | None = None,
) -> torch.Tensor:
    k1 = _velocity(model, x, _time_tensor(x, t), condition, cond_emb=cond_emb)
    k2 = _velocity(
        model, x + 0.5 * dt * k1, _time_tensor(x, t + 0.5 * dt), condition, cond_emb=cond_emb
    )
    k3 = _velocity(
        model, x + 0.5 * dt * k2, _time_tensor(x, t + 0.5 * dt), condition, cond_emb=cond_emb
    )
    k4 = _velocity(model, x + dt * k3, _time_tensor(x, t + dt), condition, cond_emb=cond_emb)

    return x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


@torch.inference_mode()
def solve_flow_ode(
    model: nn.Module,
    *,
    n_samples: int,
    data_dim: int,
    condition: torch.Tensor,
    steps: int,
    solver: SolverName | str,
    device: torch.device,
    seed: int | None = None,
    trajectory_stride: int = 1,
    initial_noise: torch.Tensor | None = None,
) -> torch.Tensor:
    """Solve dx/dt = v_theta(x, t, c) from t=0 to t=1.

    Returns
    -------
    torch.Tensor
        CPU tensor with shape ``(frames_returned, n_samples, data_dim)``.
    """
    if n_samples <= 0:
        raise ValueError("n_samples must be positive.")
    if data_dim <= 0:
        raise ValueError("data_dim must be positive.")
    if steps <= 0:
        raise ValueError("steps must be positive.")
    if trajectory_stride <= 0:
        raise ValueError("trajectory_stride must be positive.")
    if condition.ndim != 2:
        raise ValueError(
            f"Expected condition shape (batch, cond_dim), got {tuple(condition.shape)}"
        )
    if condition.shape[0] != n_samples:
        raise ValueError("condition batch size must equal n_samples.")

    solver_name = SolverName(solver)

    if initial_noise is not None:
        if initial_noise.shape != (n_samples, data_dim):
            raise ValueError(
                f"initial_noise must have shape {(n_samples, data_dim)}, "
                f"got {tuple(initial_noise.shape)}"
            )
        x = initial_noise.detach().to(device=device, dtype=torch.float32).clone()
    else:
        generator = None
        if seed is not None:
            generator = torch.Generator(device=device)
            generator.manual_seed(seed)

        x = torch.randn(
            (n_samples, data_dim),
            generator=generator,
            device=device,
            dtype=torch.float32,
        )

    condition = condition.to(device=device, dtype=x.dtype)

    cond_emb: torch.Tensor | None = None
    if hasattr(model, "condition_embedding") and callable(model.condition_embedding):
        try:
            cond_emb = model.condition_embedding(condition)
        except Exception:
            cond_emb = None

    dt = 1.0 / steps
    trajectory: list[torch.Tensor] = [x.detach().cpu()]

    for step in range(steps):
        t = step * dt

        if solver_name == SolverName.EULER:
            x = _euler_step(model, x, t, dt, condition, cond_emb=cond_emb)
        elif solver_name == SolverName.MIDPOINT:
            x = _midpoint_step(model, x, t, dt, condition, cond_emb=cond_emb)
        elif solver_name == SolverName.RK4:
            x = _rk4_step(model, x, t, dt, condition, cond_emb=cond_emb)
        else:
            raise ValueError(f"Unsupported solver: {solver_name}")

        current_step = step + 1
        if current_step % trajectory_stride == 0 or current_step == steps:
            trajectory.append(x.detach().cpu())

    return torch.stack(trajectory, dim=0)
