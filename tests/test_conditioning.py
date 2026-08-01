from __future__ import annotations

import pytest
import torch

from flowtaxi.ml.conditioning import encode_hour


def test_encode_hour_scalar_input() -> None:
    """Test scalar hour input with and without repetition count n."""
    enc = encode_hour(0)
    assert enc.shape == (1, 2)
    assert enc.dtype == torch.float32
    assert torch.allclose(enc, torch.tensor([[0.0, 1.0]]), atol=1e-6)

    enc_rep = encode_hour(18, n=10)
    assert enc_rep.shape == (10, 2)
    assert torch.all(enc_rep[:, 0] == enc_rep[0, 0])
    assert torch.all(enc_rep[:, 1] == enc_rep[0, 1])

    enc_zero = encode_hour(5, n=0)
    assert enc_zero.shape == (0, 2)


def test_encode_hour_1d_tensor_input() -> None:
    """Test 1D tensor of hours."""
    hours = torch.tensor([0, 6, 12, 18, 23])
    enc = encode_hour(hours)
    assert enc.shape == (5, 2)

    enc_n = encode_hour(hours, n=5)
    assert enc_n.shape == (5, 2)


def test_encode_hour_cyclic_behavior() -> None:
    """Test that cyclic encoding places hour 23 close to hour 0."""
    hours = torch.tensor([0, 6, 12, 18, 23])
    enc = encode_hour(hours)

    # Check key angles
    assert torch.isclose(enc[0, 0], torch.tensor(0.0), atol=1e-6)  # sin(0)
    assert torch.isclose(enc[0, 1], torch.tensor(1.0), atol=1e-6)  # cos(0)

    assert torch.isclose(enc[1, 0], torch.tensor(1.0), atol=1e-6)  # sin(pi/2)
    assert torch.isclose(enc[1, 1], torch.tensor(0.0), atol=1e-6)  # cos(pi/2)

    assert torch.isclose(enc[2, 0], torch.tensor(0.0), atol=1e-6)  # sin(pi)
    assert torch.isclose(enc[2, 1], torch.tensor(-1.0), atol=1e-6)  # cos(pi)

    # Distance between hour 0 and hour 23 vs hour 0 and hour 12
    dist_0_23 = float(torch.norm(enc[0] - enc[4]))
    dist_0_12 = float(torch.norm(enc[0] - enc[2]))

    assert dist_0_23 < dist_0_12
    assert dist_0_23 < 0.3  # approx 2 * sin(pi / 24) = 0.261


def test_encode_hour_invalid_inputs() -> None:
    """Test error handling for invalid hour inputs."""
    with pytest.raises(ValueError, match="Hour values must be in \\[0, 23\\]"):
        encode_hour(-1)

    with pytest.raises(ValueError, match="Hour values must be in \\[0, 23\\]"):
        encode_hour(24)

    with pytest.raises(ValueError, match="Hour values must be integer-valued"):
        encode_hour(torch.tensor([12.5]))

    with pytest.raises(ValueError, match="n must be non-negative"):
        encode_hour(5, n=-1)

    with pytest.raises(ValueError, match="Expected 5 hour values, got 2"):
        encode_hour(torch.tensor([1, 2]), n=5)

    with pytest.raises(ValueError, match="Expected scalar or 1D hour tensor"):
        encode_hour(torch.zeros((2, 2)))


def test_encode_hour_dtype_and_device() -> None:
    """Test float dtype and device options."""
    enc = encode_hour(12, dtype=torch.float64)
    assert enc.dtype == torch.float64
