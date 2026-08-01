from __future__ import annotations

import pytest
import torch

from flowtaxi.ml.network import (
    ConditionalVectorFieldMLP,
    FiLMResidualBlock,
    FourierFeatures,
    SinusoidalTimeEmbedding,
)


def test_sinusoidal_time_embedding_shape_and_values() -> None:
    """Test SinusoidalTimeEmbedding output shape and finite values."""
    emb_layer = SinusoidalTimeEmbedding(dim=128, max_period=10000.0)
    batch_size = 16
    t = torch.rand((batch_size, 1), dtype=torch.float32)

    emb = emb_layer(t)
    assert emb.shape == (batch_size, 128)
    assert torch.isfinite(emb).all()

    # Test odd dimension padding
    emb_odd = SinusoidalTimeEmbedding(dim=3)(t)
    assert emb_odd.shape == (batch_size, 3)
    assert torch.isfinite(emb_odd).all()


def test_sinusoidal_time_embedding_invalid_inputs() -> None:
    """Test error handling for invalid parameters and inputs."""
    with pytest.raises(ValueError, match="Time embedding dimension must be at least 2"):
        SinusoidalTimeEmbedding(dim=1)

    with pytest.raises(ValueError, match="max_period must be greater than 1"):
        SinusoidalTimeEmbedding(dim=64, max_period=0.5)

    emb_layer = SinusoidalTimeEmbedding(dim=64)
    with pytest.raises(ValueError, match="Expected t shape \\(batch, 1\\)"):
        emb_layer(torch.rand((16,)))

    with pytest.raises(ValueError, match="Expected t shape \\(batch, 1\\)"):
        emb_layer(torch.rand((16, 2)))


def test_fourier_features_shape_and_values() -> None:
    """Test FourierFeatures with and without features enabled."""
    ff_layer = FourierFeatures(data_dim=2, num_features=16, scale=4.0)
    assert ff_layer.out_dim == 32

    batch_size = 8
    x = torch.randn((batch_size, 2))
    feats = ff_layer(x)
    assert feats.shape == (batch_size, 32)
    assert torch.isfinite(feats).all()

    # Disabled features (num_features = 0)
    ff_disabled = FourierFeatures(data_dim=2, num_features=0, scale=4.0)
    assert ff_disabled.out_dim == 0
    feats_zero = ff_disabled(x)
    assert feats_zero.shape == (batch_size, 0)


def test_fourier_features_invalid_inputs() -> None:
    """Test invalid arguments for FourierFeatures."""
    with pytest.raises(ValueError, match="data_dim must be positive"):
        FourierFeatures(data_dim=0, num_features=16, scale=4.0)

    with pytest.raises(ValueError, match="num_features must be non-negative"):
        FourierFeatures(data_dim=2, num_features=-1, scale=4.0)

    with pytest.raises(ValueError, match="scale must be positive"):
        FourierFeatures(data_dim=2, num_features=16, scale=0.0)

    ff_layer = FourierFeatures(data_dim=2, num_features=16, scale=4.0)
    with pytest.raises(ValueError, match="Expected x shape \\(batch, 2\\)"):
        ff_layer(torch.randn((8, 3)))


def test_film_residual_block() -> None:
    """Test FiLMResidualBlock forward execution and error checks."""
    block = FiLMResidualBlock(hidden_dim=64, cond_dim=32)
    batch_size = 4
    h = torch.randn((batch_size, 64))
    cond_emb = torch.randn((batch_size, 32))

    out = block(h, cond_emb)
    assert out.shape == (batch_size, 64)
    assert torch.isfinite(out).all()

    with pytest.raises(ValueError, match="hidden_dim must be positive"):
        FiLMResidualBlock(hidden_dim=0, cond_dim=32)

    with pytest.raises(ValueError, match="cond_dim must be positive"):
        FiLMResidualBlock(hidden_dim=64, cond_dim=0)


def test_conditional_vector_field_mlp_forward() -> None:
    """Test ConditionalVectorFieldMLP forward pass and output properties."""
    model = ConditionalVectorFieldMLP(
        data_dim=2,
        condition_dim=2,
        hour_emb_dim=32,
        time_emb_dim=64,
        spatial_fourier_features=16,
        spatial_fourier_scale=4.0,
        hidden_dim=128,
        num_residual_blocks=2,
    )

    batch_size = 16
    x = torch.randn((batch_size, 2))
    t = torch.rand((batch_size, 1))
    condition = torch.randn((batch_size, 2))

    v = model(x, t, condition)
    assert v.shape == (batch_size, 2)
    assert torch.isfinite(v).all()


def test_conditional_vector_field_mlp_zero_fourier_features() -> None:
    """Test ConditionalVectorFieldMLP with spatial_fourier_features = 0."""
    model = ConditionalVectorFieldMLP(
        data_dim=2,
        condition_dim=2,
        spatial_fourier_features=0,
        hidden_dim=64,
        num_residual_blocks=1,
    )

    batch_size = 8
    x = torch.randn((batch_size, 2))
    t = torch.rand((batch_size, 1))
    condition = torch.randn((batch_size, 2))

    v = model(x, t, condition)
    assert v.shape == (batch_size, 2)
    assert torch.isfinite(v).all()


def test_conditional_vector_field_mlp_invalid_inputs() -> None:
    """Test error handling for shape mismatches and invalid arguments."""
    with pytest.raises(ValueError, match="data_dim must be positive"):
        ConditionalVectorFieldMLP(data_dim=0)

    with pytest.raises(ValueError, match="num_residual_blocks must be non-negative"):
        ConditionalVectorFieldMLP(num_residual_blocks=-1)

    model = ConditionalVectorFieldMLP(data_dim=2, condition_dim=2)

    batch_size = 8
    x = torch.randn((batch_size, 2))
    t = torch.rand((batch_size, 1))
    condition = torch.randn((batch_size, 2))

    # Mismatched x shape
    with pytest.raises(ValueError, match="Expected x shape \\(batch, 2\\)"):
        model(torch.randn((batch_size, 3)), t, condition)

    # Mismatched condition shape
    with pytest.raises(ValueError, match="Expected condition shape \\(batch, 2\\)"):
        model(x, t, torch.randn((batch_size, 3)))

    # Batch size mismatch
    with pytest.raises(ValueError, match="must have the same batch size"):
        model(x, t[:4], condition)
