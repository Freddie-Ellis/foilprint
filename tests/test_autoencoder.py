import numpy as np
import torch

from foilprint.models.autoencoder import MultiTaskShapeAE, multitask_loss
from foilprint.shape_targets import PANEL_ALPHAS_DEG, shape_sample


def _batch(nacas: list[tuple[float, ...]]) -> dict[str, torch.Tensor]:
    samples = [shape_sample(n) for n in nacas]
    return {k: torch.as_tensor(np.stack([s[k] for s in samples])) for k in samples[0]}


def test_shape_sample_contents() -> None:
    s = shape_sample((2.0, 4.0, 12.0))
    assert s["shape"].shape == (2 * 2 * 64,)
    assert s["panel_cl"].shape == PANEL_ALPHAS_DEG.shape
    assert np.all(np.diff(s["panel_cl"]) > 0)  # lift rises with angle in potential flow


def test_forward_backward_with_all_heads() -> None:
    batch = _batch([(2.0, 4.0, 12.0), (0.0, 0.0, 15.0), (2.0, 3.0, 1.0, 10.0)])
    batch["loads"] = torch.randn(3, 2)
    batch["loads_mask"] = torch.tensor([[1.0, 1.0], [0.0, 0.0], [1.0, 1.0]])
    model = MultiTaskShapeAE(n_in=batch["shape"].shape[1], n_alphas=len(PANEL_ALPHAS_DEG))
    out = model(batch["shape"], cond=torch.randn(3, 2))
    assert out["z"].shape == (3, 16)
    loss, parts = multitask_loss(out, batch)
    assert set(parts) == {"recon", "naca", "series", "reflex", "panel", "loads"}
    loss.backward()
    assert all(p.grad is not None for p in model.encoder.parameters())


def test_reflex_loss_ignores_four_digit_airfoils() -> None:
    batch = _batch([(2.0, 4.0, 12.0), (2.0, 3.0, 1.0, 10.0)])
    model = MultiTaskShapeAE(n_in=batch["shape"].shape[1], n_alphas=len(PANEL_ALPHAS_DEG))
    out = model(batch["shape"])
    _, before = multitask_loss(out, batch)
    batch["reflex"][0] = 1.0  # change the (meaningless) flag on the 4-digit airfoil
    _, after = multitask_loss(out, batch)
    assert before["reflex"] == after["reflex"]


def test_loads_head_skipped_without_conditions() -> None:
    batch = _batch([(2.0, 4.0, 12.0)])
    model = MultiTaskShapeAE(n_in=batch["shape"].shape[1], n_alphas=len(PANEL_ALPHAS_DEG))
    _, parts = multitask_loss(model(batch["shape"]), batch)
    assert "loads" not in parts
