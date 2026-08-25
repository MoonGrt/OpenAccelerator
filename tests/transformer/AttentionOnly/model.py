#!/usr/bin/env python3
"""Minimal attention-only MNIST classifier."""

import math

from transformer_quant import TransformerQuantMixin


MODEL_NAME = "AttentionOnly"


def build_model():
    import torch
    from torch import nn

    class AttentionOnly(TransformerQuantMixin, nn.Module):
        """Sixteen narrow patch tokens and one self-attention head."""

        def __init__(self):
            super().__init__()
            self.patch_embed = nn.Conv2d(1, 8, kernel_size=7, stride=7)
            self.position = nn.Parameter(torch.zeros(16, 8))
            self.norm = nn.LayerNorm(8)
            self.q_proj = nn.Linear(8, 8)
            self.k_proj = nn.Linear(8, 8)
            self.v_proj = nn.Linear(8, 8)
            self.out_proj = nn.Linear(8, 8)
            self.classifier = nn.Linear(16 * 8, 10)
            self.initialize_fake_quant()
            nn.init.trunc_normal_(self.position, std=0.02)

        def _quantized_forward(self, image):
            image = self._activation(image, 7, 0)
            patches = self._conv2d(image, self.patch_embed)
            tokens = patches.flatten(2).transpose(1, 2)
            residual = self._activation(
                tokens + self._activation(self.position, 4),
                4,
            )
            normalized = self._integer_layer_norm(residual, self.norm)

            queries = self._linear(normalized, self.q_proj)
            keys = self._linear(normalized, self.k_proj)
            values = self._linear(normalized, self.v_proj)
            queries = queries.unflatten(-1, (1, 8)).transpose(1, 2)
            keys = keys.unflatten(-1, (1, 8)).transpose(1, 2)
            values = values.unflatten(-1, (1, 8)).transpose(1, 2)

            scores = torch.matmul(queries, keys.transpose(-2, -1))
            scores = self._activation(scores / math.sqrt(8), 4)
            probabilities = self._integer_softmax(scores)
            context = self._activation(
                torch.matmul(probabilities, values),
                4,
            )
            merged = context.transpose(1, 2).flatten(2)
            tokens = self._activation(
                residual + self._linear(merged, self.out_proj),
                4,
            )
            return self._linear(tokens.flatten(1), self.classifier, False)

        def forward(self, image):
            if self.fake_quant:
                return self._quantized_forward(image)

            patches = self.patch_embed(image)
            tokens = patches.flatten(2).transpose(1, 2) + self.position
            residual = tokens
            normalized = self.norm(tokens)
            queries = self.q_proj(normalized).unflatten(-1, (1, 8)).transpose(1, 2)
            keys = self.k_proj(normalized).unflatten(-1, (1, 8)).transpose(1, 2)
            values = self.v_proj(normalized).unflatten(-1, (1, 8)).transpose(1, 2)
            scores = torch.matmul(queries, keys.transpose(-2, -1)) / math.sqrt(8)
            probabilities = torch.softmax(scores, dim=-1)
            context = torch.matmul(probabilities, values)
            merged = context.transpose(1, 2).flatten(2)
            tokens = residual + self.out_proj(merged)
            return self.classifier(tokens.flatten(1))

    return AttentionOnly()
