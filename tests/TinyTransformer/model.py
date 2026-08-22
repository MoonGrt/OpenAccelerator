#!/usr/bin/env python3
"""Small pre-norm patch Transformer for 28x28 MNIST classification."""

import math

MODEL_NAME = "TinyTransformer"


def build_model():
    import torch
    from torch import nn

    class TinyTransformer(nn.Module):
        """7x7 patches, 16-dimensional tokens, two heads and one encoder block."""

        def __init__(self):
            super().__init__()
            self.patch_embed = nn.Conv2d(1, 16, kernel_size=7, stride=7)
            self.position = nn.Parameter(torch.zeros(16, 16))

            self.norm1 = nn.LayerNorm(16)
            self.q_proj = nn.Linear(16, 16)
            self.k_proj = nn.Linear(16, 16)
            self.v_proj = nn.Linear(16, 16)
            self.out_proj = nn.Linear(16, 16)

            self.norm2 = nn.LayerNorm(16)
            self.fc1 = nn.Linear(16, 32)
            self.gelu = nn.GELU(approximate="tanh")
            self.fc2 = nn.Linear(32, 16)
            self.classifier = nn.Linear(16, 10)
            self.fake_quant = False

            nn.init.trunc_normal_(self.position, std=0.02)

        @staticmethod
        def _activation(value, bits, low=-128):
            quantized = torch.clamp(torch.round(value * (1 << bits)), low, 127) / (1 << bits)
            return value + (quantized - value).detach()

        @staticmethod
        def _weight(module):
            maximum = float(module.weight.detach().abs().max())
            bits = 7 if maximum <= 0 else max(0, min(15, int(math.floor(math.log2(127 / maximum)))))
            quantized = torch.clamp(torch.round(module.weight * (1 << bits)), -127, 127) / (1 << bits)
            return module.weight + (quantized - module.weight).detach()

        def _linear(self, value, module, quantize=True):
            result = nn.functional.linear(value, self._weight(module), module.bias)
            return self._activation(result, 4) if quantize else result

        @staticmethod
        def _integer_layer_norm(value, module):
            source = torch.round(value * 16).to(torch.int64)
            length = source.shape[-1]
            mean = torch.trunc(source.sum(dim=-1).float() / length).to(torch.int64)
            difference = source - mean.unsqueeze(-1)
            variance = (difference * difference).sum(dim=-1) // length
            denominator = torch.clamp(torch.floor(torch.sqrt(variance.float())).to(torch.int64), min=1)
            normalized = torch.trunc(difference.float() * 16 / denominator.unsqueeze(-1)).to(torch.int64)
            normalized = torch.clamp(normalized, -128, 127)
            gamma = torch.clamp(torch.round(module.weight * 64), -127, 127).to(torch.int64)
            beta = torch.clamp(torch.round(module.bias * 16), -128, 127).to(torch.int64)
            product = normalized * gamma
            affine = torch.sign(product) * ((torch.abs(product) + 32) // 64) + beta
            exact = torch.clamp(affine, -128, 127).float() / 16
            differentiable = module(value)
            return differentiable + (exact - differentiable).detach()

        @staticmethod
        def _integer_softmax(value):
            source = torch.round(value * 16).to(torch.int64)
            difference = torch.clamp(source.max(dim=-1, keepdim=True).values - source, 0, 255)
            exponent = torch.floor(torch.exp(-difference.float() / 16) * 32767 + 0.5).to(torch.int64)
            total = exponent.sum(dim=-1, keepdim=True)
            exact = torch.clamp((exponent * 128 + total // 2) // total, 0, 127).float() / 128
            differentiable = torch.softmax(value, dim=-1)
            return differentiable + (exact - differentiable).detach()

        def enable_fake_quant(self, enabled=True):
            self.fake_quant = enabled
            return self

        def forward(self, value):
            if self.fake_quant:
                value = self._activation(value, 7, 0)
                patches = nn.functional.conv2d(value, self._weight(self.patch_embed),
                    self.patch_embed.bias, stride=self.patch_embed.stride)
                tokens = self._activation(patches.flatten(2).transpose(1, 2), 4)
                residual = self._activation(tokens + self._activation(self.position, 4), 4)
                normalized = self._integer_layer_norm(residual, self.norm1)
                queries = self._linear(normalized, self.q_proj).unflatten(-1, (2, 8)).transpose(1, 2)
                keys = self._linear(normalized, self.k_proj).unflatten(-1, (2, 8)).transpose(1, 2)
                values = self._linear(normalized, self.v_proj).unflatten(-1, (2, 8)).transpose(1, 2)
                scores = self._activation(torch.matmul(queries, keys.transpose(-2, -1)) / math.sqrt(8), 4)
                probabilities = self._integer_softmax(scores)
                context = self._activation(torch.matmul(probabilities, values), 4)
                merged = context.transpose(1, 2).flatten(2)
                tokens = self._activation(residual + self._linear(merged, self.out_proj), 4)
                residual = tokens
                hidden = self._integer_layer_norm(tokens, self.norm2)
                hidden = self._linear(hidden, self.fc1)
                hidden = self._activation(self.gelu(hidden), 4)
                hidden = self._linear(hidden, self.fc2)
                tokens = self._activation(residual + hidden, 4)
                return self._linear(tokens.mean(dim=1), self.classifier, False)

            patches = self.patch_embed(value)
            tokens = patches.flatten(2).transpose(1, 2)
            tokens = tokens + self.position

            residual = tokens
            normalized = self.norm1(tokens)
            queries = self.q_proj(normalized).unflatten(-1, (2, 8)).transpose(1, 2)
            keys = self.k_proj(normalized).unflatten(-1, (2, 8)).transpose(1, 2)
            values = self.v_proj(normalized).unflatten(-1, (2, 8)).transpose(1, 2)
            scores = torch.matmul(queries, keys.transpose(-2, -1)) / math.sqrt(8)
            probabilities = torch.softmax(scores, dim=-1)
            context = torch.matmul(probabilities, values)
            merged = context.transpose(1, 2).flatten(2)
            tokens = residual + self.out_proj(merged)

            residual = tokens
            hidden = self.norm2(tokens)
            hidden = self.fc1(hidden)
            hidden = self.gelu(hidden)
            hidden = self.fc2(hidden)
            tokens = residual + hidden

            pooled = tokens.mean(dim=1)
            return self.classifier(pooled)

    return TinyTransformer()
