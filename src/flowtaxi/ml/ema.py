from __future__ import annotations

import copy
from collections.abc import Mapping

import torch
from torch import nn


class ExponentialMovingAverage:
    """Maintain an EMA copy of a torch module."""

    def __init__(self, model: nn.Module, *, decay: float) -> None:
        if not 0.0 < decay < 1.0:
            raise ValueError("EMA decay must be in the open interval (0, 1).")

        self.decay = decay
        self.module = copy.deepcopy(model)
        self.module.requires_grad_(False)
        self.module.eval()

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        ema_params = dict(self.module.named_parameters())
        model_params = dict(model.named_parameters())

        if ema_params.keys() != model_params.keys():
            raise ValueError("EMA model parameters do not match source model parameters.")

        for name, model_param in model_params.items():
            ema_param = ema_params[name]
            if torch.is_floating_point(ema_param):
                ema_param.mul_(self.decay).add_(model_param.detach(), alpha=1.0 - self.decay)
            else:
                ema_param.copy_(model_param.detach())

        ema_buffers = dict(self.module.named_buffers())
        model_buffers = dict(model.named_buffers())

        if ema_buffers.keys() != model_buffers.keys():
            raise ValueError("EMA model buffers do not match source model buffers.")

        for name, model_buffer in model_buffers.items():
            ema_buffers[name].copy_(model_buffer.detach())

    def to(self, device: torch.device) -> ExponentialMovingAverage:
        self.module.to(device)
        return self

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {
            key: value.detach().clone()
            for key, value in self.module.state_dict().items()
            if isinstance(value, torch.Tensor)
        }

    def load_state_dict(self, state_dict: Mapping[str, torch.Tensor]) -> None:
        self.module.load_state_dict(state_dict)

    def copy_to(self, model: nn.Module) -> None:
        model.load_state_dict(self.module.state_dict())
