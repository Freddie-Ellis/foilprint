"""Airfoil surface geometry for the shape encoder and the panel method."""

from __future__ import annotations

import numpy as np
from airfrans.naca_generator import naca_generator


def naca_surface(naca: tuple[float, ...], n_per_side: int = 100) -> np.ndarray:
    """Closed airfoil outline, shape ``(2 * n_per_side + 1, 2)``.

    Uses the same generator AirfRANS used to build its meshes, with cosine
    spacing and a closed trailing edge. Point order is
    TE -> upper surface -> LE -> lower surface -> TE (first == last).
    """
    return naca_generator(np.asarray(naca, dtype=float), nb_samples=n_per_side, verbose=False)


def encoder_input(naca: tuple[float, ...], n_per_side: int = 64) -> np.ndarray:
    """Flattened outline used as the shape encoder's input, float32.

    The repeated closing point is dropped, so the length is ``2 * (2 * n_per_side)``.
    """
    pts = naca_surface(naca, n_per_side)[:-1]
    return pts.astype(np.float32).reshape(-1)


def mirror_encoder_input(outlines: np.ndarray) -> np.ndarray:
    """``encoder_input`` of the same airfoils flipped upside down (y -> -y), (n, 4 * n_per_side).

    The trailing edge stays first and the other points are reversed, so the outline is still traversed in the
    order ``naca_surface`` uses.
    """
    pts = outlines.reshape(len(outlines), -1, 2)
    flipped = np.concatenate([pts[:, :1], pts[:, :0:-1]], axis=1) * np.array([1.0, -1.0], dtype=pts.dtype)
    return flipped.reshape(outlines.shape)
