from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from flowtaxi.ml.network import ConditionalVectorFieldMLP
from flowtaxi.ml.ode_solver import SolverName, solve_flow_ode
from flowtaxi.ml.sampling import sample_final_points, sample_trajectory


class ConstantVectorField(nn.Module):
    """Constant vector field v(x, t, c) = v_0."""

    def __init__(self, v_0: torch.Tensor) -> None:
        super().__init__()
        self.v_0 = v_0

    def forward(
        self,
        x: torch.Tensor,
        _t: torch.Tensor,
        _condition: torch.Tensor,
    ) -> torch.Tensor:
        _ = x
        return self.v_0.expand_as(x)


class IdentityVectorField(nn.Module):
    """Linear vector field v(x, t, c) = x, corresponding to dx/dt = x (solution x(t) = x_0 * e^t)."""

    def forward(
        self,
        x: torch.Tensor,
        _t: torch.Tensor,
        _condition: torch.Tensor,
    ) -> torch.Tensor:
        return x


class TimeLinearVectorField(nn.Module):
    """Time-dependent vector field v(x, t, c) = t, solution x(1) = x_0 + 0.5."""

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        _condition: torch.Tensor,
    ) -> torch.Tensor:
        return t.expand_as(x)


def test_solve_flow_ode_constant_vector_field() -> None:
    """Test Euler, midpoint, and RK4 on a constant vector field (exact for all solvers)."""
    v_0 = torch.tensor([1.5, -2.5], dtype=torch.float32)
    model = ConstantVectorField(v_0)

    n_samples = 10
    data_dim = 2
    condition = torch.zeros((n_samples, 2), dtype=torch.float32)
    initial_noise = torch.ones((n_samples, data_dim), dtype=torch.float32)

    for solver in [SolverName.EULER, SolverName.MIDPOINT, SolverName.RK4]:
        traj = solve_flow_ode(
            model,
            n_samples=n_samples,
            data_dim=data_dim,
            condition=condition,
            steps=10,
            solver=solver,
            device=torch.device("cpu"),
            initial_noise=initial_noise,
        )

        assert traj.shape == (11, n_samples, data_dim)
        # Expected x(1) = x(0) + v_0 * 1.0 = [1.0 + 1.5, 1.0 - 2.5] = [2.5, -1.5]
        expected_final = initial_noise + v_0
        assert torch.allclose(traj[-1], expected_final, atol=1e-5)


def test_solve_flow_ode_linear_vector_field_accuracy() -> None:
    """Test solver accuracy order on dx/dt = x (solution x(1) = x_0 * e)."""
    model = IdentityVectorField()

    n_samples = 4
    data_dim = 2
    condition = torch.zeros((n_samples, 2), dtype=torch.float32)
    initial_noise = torch.ones((n_samples, data_dim), dtype=torch.float32)
    exact_final = initial_noise * math.exp(1.0)

    steps = 10
    device = torch.device("cpu")

    err_euler = float(
        torch.abs(
            solve_flow_ode(
                model,
                n_samples=n_samples,
                data_dim=data_dim,
                condition=condition,
                steps=steps,
                solver=SolverName.EULER,
                device=device,
                initial_noise=initial_noise,
            )[-1]
            - exact_final
        ).max()
    )

    err_midpoint = float(
        torch.abs(
            solve_flow_ode(
                model,
                n_samples=n_samples,
                data_dim=data_dim,
                condition=condition,
                steps=steps,
                solver=SolverName.MIDPOINT,
                device=device,
                initial_noise=initial_noise,
            )[-1]
            - exact_final
        ).max()
    )

    err_rk4 = float(
        torch.abs(
            solve_flow_ode(
                model,
                n_samples=n_samples,
                data_dim=data_dim,
                condition=condition,
                steps=steps,
                solver=SolverName.RK4,
                device=device,
                initial_noise=initial_noise,
            )[-1]
            - exact_final
        ).max()
    )

    # Higher order solvers must have lower truncation errors
    assert err_rk4 < err_midpoint < err_euler
    assert err_rk4 < 1e-4  # RK4 error is very small even at 10 steps


def test_solve_flow_ode_time_dependent_linear_field() -> None:
    """Test dx/dt = t, exact solution x(1) = x_0 + 0.5."""
    model = TimeLinearVectorField()

    n_samples = 5
    data_dim = 2
    condition = torch.zeros((n_samples, 2), dtype=torch.float32)
    initial_noise = torch.zeros((n_samples, data_dim), dtype=torch.float32)

    traj_rk4 = solve_flow_ode(
        model,
        n_samples=n_samples,
        data_dim=data_dim,
        condition=condition,
        steps=20,
        solver=SolverName.RK4,
        device=torch.device("cpu"),
        initial_noise=initial_noise,
    )

    expected_final = initial_noise + 0.5
    assert torch.allclose(traj_rk4[-1], expected_final, atol=1e-5)


def test_solve_flow_ode_trajectory_stride() -> None:
    """Test returned trajectory frames under different stride values."""
    model = TimeLinearVectorField()
    n_samples = 4
    data_dim = 2
    condition = torch.zeros((n_samples, 2), dtype=torch.float32)
    device = torch.device("cpu")

    # Stride 1: 10 steps -> 11 frames
    t1 = solve_flow_ode(
        model,
        n_samples=n_samples,
        data_dim=data_dim,
        condition=condition,
        steps=10,
        solver=SolverName.MIDPOINT,
        device=device,
        trajectory_stride=1,
    )
    assert t1.shape == (11, n_samples, data_dim)

    # Stride 2: 10 steps -> 6 frames (step 0, 2, 4, 6, 8, 10)
    t2 = solve_flow_ode(
        model,
        n_samples=n_samples,
        data_dim=data_dim,
        condition=condition,
        steps=10,
        solver=SolverName.MIDPOINT,
        device=device,
        trajectory_stride=2,
    )
    assert t2.shape == (6, n_samples, data_dim)

    # Stride 10: 10 steps -> 2 frames (step 0 and step 10)
    t3 = solve_flow_ode(
        model,
        n_samples=n_samples,
        data_dim=data_dim,
        condition=condition,
        steps=10,
        solver=SolverName.MIDPOINT,
        device=device,
        trajectory_stride=10,
    )
    assert t3.shape == (2, n_samples, data_dim)


def test_solve_flow_ode_reproducibility() -> None:
    """Test seed reproducibility."""
    model = ConditionalVectorFieldMLP(hidden_dim=32, num_residual_blocks=1)
    condition = torch.randn((8, 2))

    t1 = solve_flow_ode(
        model,
        n_samples=8,
        data_dim=2,
        condition=condition,
        steps=10,
        solver=SolverName.EULER,
        device=torch.device("cpu"),
        seed=123,
    )

    t2 = solve_flow_ode(
        model,
        n_samples=8,
        data_dim=2,
        condition=condition,
        steps=10,
        solver=SolverName.EULER,
        device=torch.device("cpu"),
        seed=123,
    )

    assert torch.equal(t1, t2)


def test_solve_flow_ode_invalid_inputs() -> None:
    """Test input validations in solve_flow_ode."""
    model = TimeLinearVectorField()
    condition = torch.zeros((4, 2))
    device = torch.device("cpu")

    with pytest.raises(ValueError, match="n_samples must be positive"):
        solve_flow_ode(
            model,
            n_samples=0,
            data_dim=2,
            condition=condition,
            steps=10,
            solver=SolverName.EULER,
            device=device,
        )

    with pytest.raises(ValueError, match="steps must be positive"):
        solve_flow_ode(
            model,
            n_samples=4,
            data_dim=2,
            condition=condition,
            steps=0,
            solver=SolverName.EULER,
            device=device,
        )

    with pytest.raises(ValueError, match="trajectory_stride must be positive"):
        solve_flow_ode(
            model,
            n_samples=4,
            data_dim=2,
            condition=condition,
            steps=10,
            solver=SolverName.EULER,
            device=device,
            trajectory_stride=0,
        )

    with pytest.raises(ValueError, match="condition batch size must equal n_samples"):
        solve_flow_ode(
            model,
            n_samples=4,
            data_dim=2,
            condition=torch.zeros((2, 2)),
            steps=10,
            solver=SolverName.EULER,
            device=device,
        )

    with pytest.raises(ValueError, match=r"initial_noise must have shape \(4, 2\)"):
        solve_flow_ode(
            model,
            n_samples=4,
            data_dim=2,
            condition=condition,
            steps=10,
            solver=SolverName.EULER,
            device=device,
            initial_noise=torch.zeros((4, 3)),
        )

    with pytest.raises(ValueError):
        solve_flow_ode(
            model,
            n_samples=4,
            data_dim=2,
            condition=condition,
            steps=10,
            solver="invalid_solver",
            device=device,
        )


def test_sampling_high_level_helpers() -> None:
    """Test sample_trajectory and sample_final_points from sampling module."""
    model = ConditionalVectorFieldMLP(hidden_dim=32, num_residual_blocks=1)
    device = torch.device("cpu")

    traj = sample_trajectory(
        model,
        target_hour=18,
        n_samples=16,
        steps=10,
        solver="midpoint",
        device=device,
        seed=42,
    )
    assert traj.shape == (11, 16, 2)
    assert torch.isfinite(traj).all()

    final_pts = sample_final_points(
        model,
        target_hour=18,
        n_samples=16,
        steps=10,
        solver="midpoint",
        device=device,
        seed=42,
    )
    assert final_pts.shape == (16, 2)
    assert torch.isfinite(final_pts).all()
    assert torch.allclose(final_pts, traj[-1])
