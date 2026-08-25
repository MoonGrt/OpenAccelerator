#!/usr/bin/env python3
"""Small pre-norm patch Transformer for 28x28 MNIST classification."""

import math

from transformer_quant import TransformerQuantMixin

MODEL_NAME = "TinyTransformer"


def build_model():
    import torch
    from torch import nn

    class TinyTransformer(TransformerQuantMixin, nn.Module):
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
            self.initialize_fake_quant()

            nn.init.trunc_normal_(self.position, std=0.02)

        def forward(self, value):
            if self.fake_quant:
                value = self._activation(value, 7, 0)
                patches = self._conv2d(value, self.patch_embed)
                tokens = patches.flatten(2).transpose(1, 2)
                residual = self._activation(tokens + self._activation(self.position, 4), 4)
                normalized = self._integer_layer_norm(residual, self.norm1)
                queries = self._linear(normalized, self.q_proj)
                keys = self._linear(normalized, self.k_proj)
                values = self._linear(normalized, self.v_proj)
                queries = queries.unflatten(-1, (2, 8)).transpose(1, 2)
                keys = keys.unflatten(-1, (2, 8)).transpose(1, 2)
                values = values.unflatten(-1, (2, 8)).transpose(1, 2)
                scores = torch.matmul(queries, keys.transpose(-2, -1))
                scores = self._activation(scores / math.sqrt(8), 4)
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
