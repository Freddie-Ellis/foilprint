"""FiLM-conditioned point-wise flow network.

Each mesh point is processed independently by a residual MLP whose layers are
scaled and shifted (FiLM) by a per-case condition vector:

    cond = [z (shape latent), AoA, log10 Re]  ->  (gamma_l, beta_l) for every layer l
    h_0  = GELU(W_in x)
    h_l  = h_{l-1} + GELU((1 + gamma_l) * (W_l h_{l-1}) + beta_l)
    y    = W_out h_L

``x`` holds the point's own features (position, wall distance, normals and
the panel-method prior there). ``y`` is the correction to the prior (u, v, Cp)
plus an auxiliary eddy-viscosity channel; see ``train_flow``.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .autoencoder import mlp


class FiLMFlowNet(nn.Module):
    def __init__(
        self,
        n_features: int,
        n_cond: int,
        n_out: int = 4,
        width: int = 256,
        depth: int = 6,
        cond_hidden: int = 128,
    ) -> None:
        super().__init__()
        self.width, self.depth = width, depth
        self.inp = nn.Linear(n_features, width)
        self.layers = nn.ModuleList(nn.Linear(width, width) for _ in range(depth))
        self.film = mlp([n_cond, cond_hidden, 2 * width * depth])
        self.out = nn.Linear(width, n_out)
        nn.init.zeros_(self.film[-1].weight)  # start as a plain MLP: gamma = beta = 0
        nn.init.zeros_(self.film[-1].bias)

    def forward(self, features: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """``features`` (B, P, n_features), ``cond`` (B, n_cond) -> (B, P, n_out)."""
        film = self.film(cond).view(-1, self.depth, 2, 1, self.width)
        h = F.gelu(self.inp(features))
        for i, layer in enumerate(self.layers):
            gamma, beta = film[:, i, 0], film[:, i, 1]
            h = h + F.gelu((1.0 + gamma) * layer(h) + beta)
        return self.out(h)
