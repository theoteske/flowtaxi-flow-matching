from __future__ import annotations

import math

import torch


def encode_hour(
    hour: int | torch.Tensor,
    *,
    n: int | None = None,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Encode hour-of-day as cyclic sin/cos features.

    Parameters
    ----------
    hour:
        Scalar hour or 1D tensor of hours. Valid values are integers in [0, 23].
    n:
        If ``hour`` is scalar, repeat it ``n`` times. If ``hour`` is already a
        1D tensor and ``n`` is provided, its length must equal ``n``.
    device:
        Output device.
    dtype:
        Floating-point dtype used for the encoding.

    Returns
    -------
    torch.Tensor
        Tensor of shape ``(batch, 2)`` containing ``[sin(angle), cos(angle)]``.
    """
    if n is not None and n < 0:
        raise ValueError("n must be non-negative when provided.")

    h = torch.as_tensor(hour, device=device, dtype=dtype)

    if h.ndim == 0:
        h = h.repeat(n) if n is not None else h.reshape(1)
    elif h.ndim == 1:
        if n is not None and h.shape[0] != n:
            raise ValueError(f"Expected {n} hour values, got {h.shape[0]}.")
    else:
        raise ValueError(f"Expected scalar or 1D hour tensor, got shape {tuple(h.shape)}.")

    if bool(torch.any((h < 0) | (h > 23)).detach().cpu().item()):
        raise ValueError("Hour values must be in [0, 23].")

    if bool(torch.any(h != torch.floor(h)).detach().cpu().item()):
        raise ValueError("Hour values must be integer-valued.")

    angle = 2.0 * math.pi * h / 24.0
    return torch.stack([torch.sin(angle), torch.cos(angle)], dim=-1)
