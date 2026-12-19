"""Multi-task shape autoencoder.

wall points -> encoder -> z, then four heads read z:

* decoder      -> reconstructed outline (z must describe the whole shape)
* NACA head    -> NACA parameters + series and 5-digit reflex logits (organises z by known shape knobs)
* panel head   -> inviscid Cl(alpha) curve from the panel method (free physics targets)
* loads head   -> CFD Cl, Cd given (z, AoA, Re) (only where CFD loads are supplied)

AoA and Re go only into the loads head, so z stays purely geometric.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def mlp(dims: list[int]) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i, (a, b) in enumerate(zip(dims[:-1], dims[1:])):
        layers.append(nn.Linear(a, b))
        if i < len(dims) - 2:
            layers.append(nn.GELU())
    return nn.Sequential(*layers)


class MultiTaskShapeAE(nn.Module):
    def __init__(
        self, n_in: int, latent: int = 16, hidden: int = 256, n_naca: int = 5, n_alphas: int = 15
    ) -> None:
        super().__init__()
        self.encoder = mlp([n_in, hidden, hidden, latent])
        self.decoder = mlp([latent, hidden, hidden, n_in])
        self.naca_head = mlp([latent, 64, n_naca + 2])  # last two outputs: series and reflex logits
        self.panel_head = mlp([latent, 64, n_alphas])
        self.loads_head = mlp([latent + 2, 64, 64, 2])  # (z, aoa, log Re) -> (Cl, Cd)

    def encode(self, shape: torch.Tensor) -> torch.Tensor:
        return self.encoder(shape)

    def forward(self, shape: torch.Tensor, cond: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        z = self.encode(shape)
        naca = self.naca_head(z)
        out = {
            "z": z,
            "recon": self.decoder(z),
            "naca": naca[:, :-2],
            "series_logit": naca[:, -2],
            "reflex_logit": naca[:, -1],
            "panel_cl": self.panel_head(z),
        }
        if cond is not None:
            out["loads"] = self.loads_head(torch.cat([z, cond], dim=1))
        return out


# TODO: tune on the validation airfoils; these are a starting balance, not measured.
# reflex is off: 5-fold CV gave 50% accuracy (chance) -- the outline barely shows Q,
# and its noisy loss dominated model selection. The head stays for ablations.
DEFAULT_WEIGHTS: dict[str, float] = {
    "recon": 1.0, "naca": 0.1, "series": 0.05, "reflex": 0.0, "panel": 0.1, "loads": 0.1,
}


def multitask_loss(
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    weights: dict[str, float] | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Weighted sum of the head losses; heads without targets in ``batch`` are skipped."""
    w = {**DEFAULT_WEIGHTS, **(weights or {})}
    parts = {"recon": F.mse_loss(out["recon"], batch["shape"])}
    if "naca" in batch:
        mask = batch["naca_mask"]
        sq = (out["naca"] - batch["naca"]) ** 2 * mask
        parts["naca"] = sq.sum() / mask.sum().clamp_min(1.0)
        parts["series"] = F.binary_cross_entropy_with_logits(out["series_logit"], batch["series"])
    if "reflex" in batch:
        five_digit = batch["series"]  # the reflex flag only exists for 5-digit airfoils
        bce = F.binary_cross_entropy_with_logits(out["reflex_logit"], batch["reflex"], reduction="none")
        parts["reflex"] = (bce * five_digit).sum() / five_digit.sum().clamp_min(1.0)
    if "panel_cl" in batch:
        parts["panel"] = F.mse_loss(out["panel_cl"], batch["panel_cl"])
    if "loads" in batch and "loads" in out:
        mask = batch.get("loads_mask", torch.ones_like(batch["loads"]))
        sq = (out["loads"] - batch["loads"]) ** 2 * mask
        parts["loads"] = sq.sum() / mask.sum().clamp_min(1.0)
    total = torch.stack([w[k] * v for k, v in parts.items()]).sum()
    return total, {k: float(v.detach()) for k, v in parts.items()}
