"""Per-airfoil training samples for the multi-task shape autoencoder."""

from __future__ import annotations

import numpy as np

from . import geometry, panel
from .naming import naca_target

# Angles for the panel-method lift curve. Wider than AirfRANS's -5..15 deg so
# the latent learns how lift keeps changing beyond the training range.
# TODO: check whether a wider or denser sweep helps aoa_extrapolation (ablation).
PANEL_ALPHAS_DEG: np.ndarray = np.arange(-8.0, 20.0 + 1e-9, 2.0)

# Bump whenever shape_sample's contents change, so cached samples are rebuilt.
SAMPLE_VERSION: int = 2


def panel_lift_curve(
    naca: tuple[float, ...], alphas_deg: np.ndarray = PANEL_ALPHAS_DEG, n_per_side: int = 100
) -> np.ndarray:
    """Inviscid Cl at each angle from the panel method, float32."""
    outline = geometry.naca_surface(naca, n_per_side)
    return np.array(
        [panel.solve(outline, np.radians(a)).cl_kutta for a in alphas_deg], dtype=np.float32
    )


def shape_sample(naca: tuple[float, ...], n_per_side: int = 64) -> dict[str, np.ndarray]:
    """Everything the autoencoder needs that depends on geometry alone."""
    values, mask, label, reflex = naca_target(naca)
    return {
        "shape": geometry.encoder_input(naca, n_per_side),
        "naca": values,
        "naca_mask": mask,
        "series": np.float32(label),
        "reflex": np.float32(reflex),
        "panel_cl": panel_lift_curve(naca),
    }
