from __future__ import annotations

import math
from typing import cast

import torch
from torch import nn


class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal embedding for scalar flow time t in [0, 1]."""

    def __init__(self, dim: int, max_period: float = 10_000.0) -> None:
        super().__init__()

        if dim < 2:
            raise ValueError("Time embedding dimension must be at least 2.")
        if max_period <= 1.0:
            raise ValueError("max_period must be greater than 1.")

        self.dim = dim

        half_dim = dim // 2
        freqs = torch.exp(
            -math.log(max_period)
            * torch.arange(half_dim, dtype=torch.float32)
            / max(half_dim - 1, 1)
        )
        self.register_buffer("freqs", freqs, persistent=False)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        if t.ndim != 2 or t.shape[1] != 1:
            raise ValueError(f"Expected t shape (batch, 1), got {tuple(t.shape)}")

        freqs = self.freqs.to(device=t.device, dtype=t.dtype)
        args = 1000.0 * t * cast(torch.Tensor, freqs).unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)

        if emb.shape[1] < self.dim:
            emb = torch.cat([emb, emb.new_zeros((emb.shape[0], 1))], dim=-1)

        return emb


class FourierFeatures(nn.Module):
    """Random Fourier features for spatial coordinates."""

    def __init__(self, data_dim: int, num_features: int, scale: float) -> None:
        super().__init__()

        if data_dim <= 0:
            raise ValueError("data_dim must be positive.")
        if num_features < 0:
            raise ValueError("num_features must be non-negative.")
        if num_features > 0 and scale <= 0.0:
            raise ValueError("scale must be positive when num_features > 0.")

        self.data_dim = data_dim
        self.num_features = num_features

        if num_features > 0:
            matrix = torch.randn(data_dim, num_features, dtype=torch.float32) * scale
            self.register_buffer("matrix", matrix, persistent=True)
        else:
            self.register_buffer("matrix", torch.empty(data_dim, 0), persistent=False)

    @property
    def out_dim(self) -> int:
        return 2 * self.num_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2 or x.shape[1] != self.data_dim:
            raise ValueError(f"Expected x shape (batch, {self.data_dim}), got {tuple(x.shape)}")

        if self.num_features == 0:
            return x.new_empty((x.shape[0], 0))

        matrix = self.matrix.to(device=x.device, dtype=x.dtype)
        projected = (2.0 * math.pi) * (x @ cast(torch.Tensor, matrix))
        return torch.cat([torch.sin(projected), torch.cos(projected)], dim=-1)


class FiLMResidualBlock(nn.Module):
    """Residual MLP block modulated by condition embeddings."""

    def __init__(self, hidden_dim: int, cond_dim: int) -> None:
        super().__init__()

        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive.")
        if cond_dim <= 0:
            raise ValueError("cond_dim must be positive.")

        self.norm = nn.LayerNorm(hidden_dim)
        self.film = nn.Linear(cond_dim, 2 * hidden_dim)
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, h: torch.Tensor, cond_emb: torch.Tensor) -> torch.Tensor:
        scale, shift = self.film(cond_emb).chunk(2, dim=-1)

        y = self.norm(h)
        y = y * (1.0 + scale) + shift
        y = self.net(y)

        return cast(torch.Tensor, h + y / math.sqrt(2.0))


class ConditionalVectorFieldMLP(nn.Module):
    """Conditional vector field v_theta(x_t, t, c)."""

    def __init__(
        self,
        data_dim: int = 2,
        condition_dim: int = 2,
        hour_emb_dim: int = 32,
        time_emb_dim: int = 128,
        spatial_fourier_features: int = 16,
        spatial_fourier_scale: float = 4.0,
        hidden_dim: int = 256,
        num_residual_blocks: int = 4,
    ) -> None:
        super().__init__()

        if data_dim <= 0:
            raise ValueError("data_dim must be positive.")
        if condition_dim <= 0:
            raise ValueError("condition_dim must be positive.")
        if hour_emb_dim <= 0:
            raise ValueError("hour_emb_dim must be positive.")
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive.")
        if num_residual_blocks < 0:
            raise ValueError("num_residual_blocks must be non-negative.")

        self.data_dim = data_dim
        self.condition_dim = condition_dim

        self.time_embedding = SinusoidalTimeEmbedding(time_emb_dim)

        self.condition_embedding = nn.Sequential(
            nn.Linear(condition_dim, hour_emb_dim),
            nn.SiLU(),
            nn.Linear(hour_emb_dim, hour_emb_dim),
        )

        self.fourier = FourierFeatures(
            data_dim=data_dim,
            num_features=spatial_fourier_features,
            scale=spatial_fourier_scale,
        )

        input_dim = data_dim + self.fourier.out_dim + time_emb_dim + hour_emb_dim

        self.input = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
        )

        self.blocks = nn.ModuleList(
            [
                FiLMResidualBlock(hidden_dim=hidden_dim, cond_dim=hour_emb_dim)
                for _ in range(num_residual_blocks)
            ]
        )

        self.output = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, data_dim),
        )

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        condition: torch.Tensor,
        cond_emb: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if x.ndim != 2 or x.shape[1] != self.data_dim:
            raise ValueError(f"Expected x shape (batch, {self.data_dim}), got {tuple(x.shape)}")

        if condition.ndim != 2 or condition.shape[1] != self.condition_dim:
            raise ValueError(
                f"Expected condition shape (batch, {self.condition_dim}), "
                f"got {tuple(condition.shape)}"
            )

        if x.shape[0] != t.shape[0] or x.shape[0] != condition.shape[0]:
            raise ValueError("x, t, and condition must have the same batch size.")

        t_emb = self.time_embedding(t)
        if cond_emb is None:
            cond_emb = self.condition_embedding(condition)
        x_fourier = self.fourier(x)

        h = self.input(torch.cat([x, x_fourier, t_emb, cond_emb], dim=-1))

        for block in self.blocks:
            h = block(h, cond_emb)

        return cast(torch.Tensor, self.output(h))
