#!/usr/bin/env python3
"""Shared fake-quant arithmetic for the small Transformer training models.

The ordinary configuration and runtime paths never import this module.  It is
used only by PyTorch model definitions during training, export, and optional
QAT so that every example follows the same integer contract as ``fixed.py``.
"""

import math


class TransformerQuantMixin:
    """Provide straight-through versions of OpenAccel's fixed-point rules."""

    def initialize_fake_quant(self):
        self.fake_quant = False

    def enable_fake_quant(self, enabled=True):
        self.fake_quant = enabled
        return self

    @staticmethod
    def _activation(value, fraction_bits, minimum=-128):
        import torch

        scale = 1 << fraction_bits
        quantized = torch.clamp(torch.round(value * scale), minimum, 127) / scale
        return value + (quantized - value).detach()

    @staticmethod
    def _weight(module):
        import torch

        maximum = float(module.weight.detach().abs().max())
        fraction_bits = (
            7 if maximum <= 0 else max(0, min(15, int(math.floor(math.log2(127 / maximum)))))
        )
        scale = 1 << fraction_bits
        quantized = (
            torch.clamp(
                torch.round(module.weight * scale),
                -127,
                127,
            )
            / scale
        )
        return module.weight + (quantized - module.weight).detach()

    def _conv2d(self, value, module):
        from torch.nn import functional

        result = functional.conv2d(
            value,
            self._weight(module),
            module.bias,
            stride=module.stride,
            padding=module.padding,
            dilation=module.dilation,
            groups=module.groups,
        )
        return self._activation(result, 4)

    def _linear(self, value, module, quantize=True):
        from torch.nn import functional

        result = functional.linear(value, self._weight(module), module.bias)
        return self._activation(result, 4) if quantize else result

    @staticmethod
    def _integer_layer_norm(value, module):
        import torch

        source = torch.round(value * 16).to(torch.int64)
        length = source.shape[-1]
        mean = torch.trunc(source.sum(dim=-1).float() / length).to(torch.int64)
        difference = source - mean.unsqueeze(-1)
        variance = (difference * difference).sum(dim=-1) // length
        denominator = torch.clamp(
            torch.floor(torch.sqrt(variance.float())).to(torch.int64),
            min=1,
        )
        normalized = torch.trunc(difference.float() * 16 / denominator.unsqueeze(-1)).to(
            torch.int64
        )
        normalized = torch.clamp(normalized, -128, 127)

        gamma = torch.clamp(
            torch.round(module.weight * 64),
            -127,
            127,
        ).to(torch.int64)
        beta = torch.clamp(
            torch.round(module.bias * 16),
            -128,
            127,
        ).to(torch.int64)
        product = normalized * gamma
        affine = torch.sign(product) * ((torch.abs(product) + 32) // 64) + beta
        exact = torch.clamp(affine, -128, 127).float() / 16
        differentiable = module(value)
        return differentiable + (exact - differentiable).detach()

    @staticmethod
    def _integer_softmax(value):
        import torch

        source = torch.round(value * 16).to(torch.int64)
        difference = torch.clamp(
            source.max(dim=-1, keepdim=True).values - source,
            0,
            255,
        )
        exponent = torch.floor(torch.exp(-difference.float() / 16) * 32767 + 0.5).to(torch.int64)
        total = exponent.sum(dim=-1, keepdim=True)
        exact = (
            torch.clamp(
                (exponent * 128 + total // 2) // total,
                0,
                127,
            ).float()
            / 128
        )
        differentiable = torch.softmax(value, dim=-1)
        return differentiable + (exact - differentiable).detach()
