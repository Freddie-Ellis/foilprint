"""Draw the foilprint workflow and architecture with neurolume, exported to one HTML file.

Run (needs the dev extra, ``pip install -e .[dev]``; neurolume 0.1.7 or later):

    python docs/architecture.py

Layout, top level left to right: inputs -> shape autoencoder, physics prior and nearest-wall fields -> FiLM flow
network -> drag projection (with the GP drag model) -> prediction.

* Shape autoencoder (a nested system): encoder -> z, the only output used downstream. The decoder, the three
  training heads and the multi-task loss are marked training-only (drawn dimmed).
* FiLM flow network: the trained network itself, traced from its ``forward(features, cond)``: input layer, FiLM
  generator, six FiLM layers (one group each), output layer.

Every network card is a trained fold-0 module itself (no copies), so the weight lines are the real ones.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import neurolume
import torch
from torch import nn

from foilprint import paths
from foilprint.flow_data import BASE_FEATURE_NAMES, FEATURE_NAMES, NEAREST_WALL_FEATURES
from foilprint.models.autoencoder import MultiTaskShapeAE
from foilprint.models.flow import FiLMFlowNet
from foilprint.shape_targets import PANEL_ALPHAS_DEG
from foilprint.train_flow import N_OUT, FlowNorm, FlowTrainConfig, model_columns

# ------------------------------------------------------------ settings
ENCODER_PATH: Path = paths.RUNS_DIR / "shape_ae" / "full-20261211-183501" / "cand1" / "fold0" / "model.pt"
FLOW_PATH: Path = paths.RUNS_DIR / "flow" / "full-fold0-panels300" / "fold0" / "model.pt"  # fold 0: 95.9
OUT_PATH: Path = paths.REPO / "docs" / "architecture.html"
OPEN_VIEWER: bool = False  # True: also open the live viewer in the browser
# ---------------------------------------------------------------------

PRIOR_FEATURES: tuple[str, ...] = ("prior_u", "prior_v", "prior_cp", "log10_yplus_est", "bl_frac")

PRIOR_NOTES = r"""
**Panel method** (Hess–Smith, 300 panels a side): inviscid velocity and $C_p$ everywhere. 150 a side had a 3.6%
median discretisation error in wall $C_p$; 300 has 1.5%, and took fold 0 from 95.3 to 95.9.

**Law of the wall**: flat-plate friction $c_f = 0.0592\,Re_s^{-0.2}$ along the surface gives $y^+$ at every
mesh point; Musker's profile damps the panel velocity to zero at the wall.

Gives 5 of the 18 per-point features: panel $u$, $v$, $C_p$, estimated $\log_{10} y^+$, boundary-layer fraction.
"""
NEAREST_WALL_NOTES = r"""
For every mesh point, the nearest point on the panel outline (interpolated along its panel), and there:

- outward wall normal $(n_x, n_y)$
- $\log_{10}$ curvature
- signed surface position $s$: 0 at the leading edge, $+1$ / $-1$ at the trailing edge on the upper / lower side
- panel-method $C_p$ and tangential speed

6 of the 18 per-point features. Unlike the mesh's own normals (set on wall nodes only), these are set at every
point, so a point beside the leading edge sees the curvature and suction peak next to it. Fold 0: 93.6 → 95.3.
"""
LOSS_NOTES = r"""
Used only while training the shape autoencoder. At prediction time only $z$ is used.

$L = \sum_k w_k L_k$ over the heads:

- outline reconstruction: MSE, $w = 1$
- NACA digits: masked MSE, $w = 0.1$; series: BCE, $w = 0.05$; reflex flag: masked BCE, $w = 0.02$ in this run
  (0 by default since: at chance in cross-validation)
- panel-method $C_l(\alpha)$ at 15 angles: MSE, $w = 0.1$
- CFD $(C_l, C_d)$ given $(z, \alpha, \log_{10} Re)$: MSE, $w = 0.1$
"""
FILM_LAYER_NOTES = r"""
Residual FiLM layer, width 256. It updates the per-point hidden state $h$:

$$h \leftarrow h + \mathrm{GELU}\big((1 + \gamma_i)\,W_i h + \beta_i\big)$$

$\gamma_i, \beta_i$ (256 each) are this layer's slice of the FiLM generator's output, so the case's shape code
$z$, angle of attack and Reynolds number scale and shift every layer. $W_i$ is 256 × 256 (65,792 parameters).
"""
FILM_GENERATOR_NOTES = r"""
The FiLM generator reads the case condition $[z, \alpha, \log_{10} Re]$ (18 numbers) once per case:
$18 \to 128 \to 3072$, the $\gamma$ and $\beta$ for 256 channels in each of the 6 layers. It is the only part
of the flow network that sees $z$. Its last layer starts at zero, so training starts from a plain MLP.
"""
GP_NOTES = r"""
Gaussian process (ARD RBF kernel) from $[z, \alpha, \log_{10} Re]$ to pressure drag $C_{d,p}$,
fitted on the fold's training airfoils. Fold 0, 160 validation airfoils: $R^2 = 0.982$.
"""
PROJECTION_NOTES = r"""
Pressure drag and lift are linear in wall $C_p$: $C_{d,p} = g_D \cdot C_p$, $C_{l,p} = g_L \cdot C_p$
(weights match airfrans to $10^{-8}$). The smallest change that sets drag to the GP value and keeps lift:

$$\Delta C_p = G^\top (G G^\top)^{-1} \begin{bmatrix} C_{d,p}^{GP} - g_D \cdot C_p \\ 0 \end{bmatrix},
\quad G = \begin{bmatrix} g_D \\ g_L \end{bmatrix}$$

Fold 0: it took the first wall-law model from 87.7 to 91.0. With the current network it is about neutral
(95.906 raw, 95.893 projected): $C_d$ $R^2$ 0.977 → 0.982, surface pressure 1.10% → 1.19%.
"""
POINT_FEATURES_NOTES = r"""
**Per point**: one row for each of the ~181k mesh points, different at every point. Goes into the input layer.

- from the mesh (7): $x$, $y$, wall distance and its $\log_{10}$, wall normal $(n_x, n_y)$ and an on-wall flag
  (normal and flag on wall nodes only)
- from the physics prior (5): panel $u$, $v$, $C_p$, estimated $\log_{10} y^+$, boundary-layer fraction
- from the nearest wall point (6): its normal, $\log_{10}$ curvature, surface position, panel $C_p$ and speed

Not the case condition: that is a separate input of the same size, read only by the FiLM generator.
"""
CASE_CONDITION_NOTES = r"""
**Per case**: one row per airfoil and flow, the same for all of its mesh points. Read only by the FiLM generator,
which turns it into every layer's $\gamma$ and $\beta$.

- shape code $z$ (16), from the frozen shape encoder
- angle of attack [deg]
- $\log_{10} Re$

Not the point features: those are a separate input of the same size, read by the input layer.
"""
OUTPUT_NOTES = r"""
Velocity $= A + \varphi(d)\,r$ with $\varphi(d) = d/(d + 5\times10^{-5})$: exact no-slip, and the network
corrects the law-of-the-wall prior $A$. $C_p$ = panel $C_p$ + correction. $\nu_t$ is auxiliary (not scored).
"""


def _load(path: Path) -> dict[str, Any]:
    state: dict[str, Any] = torch.load(path, map_location="cpu", weights_only=False)
    return state


class LoadsHead(nn.Module):
    """The trained loads head with its two inputs kept apart, so the flow condition can be linked in by name."""

    def __init__(self, mlp: nn.Module) -> None:
        super().__init__()
        self.mlp = mlp

    def forward(self, z: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        return self.mlp(torch.cat([z, cond], dim=1))


def autoencoder_system(ae: MultiTaskShapeAE, n_in: int, latent: int) -> neurolume.System:
    """Encoder -> z; the training-only heads feed the loss block."""
    s = neurolume.System("Shape autoencoder")
    encoder = s.add("encoder", ae.encoder, (n_in,), label=f"Encoder: outline to z ({latent})")
    decoder = s.add("decoder", ae.decoder, (latent,), label="Decoder: rebuild outline", training_only=True)
    naca = s.add("naca_head", ae.naca_head, (latent,), label="NACA head: digits, series", training_only=True)
    panel = s.add("panel_head", ae.panel_head, (latent,), label="Panel head: Cl at 15 angles", training_only=True)
    loads = s.add("loads_head", LoadsHead(ae.loads_head), [(latent,), (2,)], label="Loads head: CFD Cl, Cd",
                  training_only=True)
    loss = s.block("loss", label="Multi-task loss", notes=LOSS_NOTES, training_only=True)
    z_out = s.block("z", label=f"z: shape code ({latent})", input_shape=[latent],
                    description="The only output used downstream")
    s.connect(encoder, z_out, label=f"z ({latent})")
    for head in (decoder, naca, panel, loads):
        s.connect(encoder, head, label=f"z ({latent})", **({"to": "z"} if head is loads else {}))
        s.connect(head, loss, label="prediction vs target")
    return s


def flow_graph(flow: FiLMFlowNet, n_feat: int, n_cond: int) -> Any:
    """The trained flow network traced from ``forward(features, cond)``, with readable names and the layer maths."""
    graph = neurolume.to_graph(flow, [(n_feat,), (n_cond,)])
    group_labels = {"film": "FiLM generator", "layers": f"{flow.depth} FiLM layers"}
    group_labels.update({f"layers.{i}": f"FiLM layer {i + 1}" for i in range(flow.depth)})
    for group in graph.groups:
        group.label = group_labels.get(group.id, group.label)
    # Short, so the input cards show them whole; what is in each is in its notes and on the links into it.
    node_labels = {"features": f"Per point ({n_feat})", "cond": f"Per case ({n_cond})",
                   "inp": f"Input layer: {n_feat} to {flow.width}", "out": f"Output layer: {flow.width} to u, v, Cp, nu_t"}
    node_notes = {"features": POINT_FEATURES_NOTES, "cond": CASE_CONDITION_NOTES}
    for node in graph.nodes:
        node.label = node_labels.get(node.id, node.label)
        if node.id in node_notes:
            node.notes = node_notes[node.id]
        if node.group == "film" and node.type == "dense":
            node.notes = FILM_GENERATOR_NOTES
    for i in range(flow.depth):
        name_film_layer(graph, i + 1, [n for n in graph.nodes if n.group == f"layers.{i}"])
    return graph


def name_film_layer(graph: Any, number: int, nodes: list[Any]) -> None:
    """Name one FiLM layer's traced operations by their role in h <- h + GELU((1 + gamma) W h + beta).

    The trace gives them in forward order: gamma and beta (slices of the generator output), 1 + gamma, W h,
    the product, + beta with the GELU, and the skip connection. The layer view titles its columns with node
    ids, so the ids are renamed too, not only the labels.
    """
    roles = [("getitem", "gamma", "γ: scale", r"This layer's $\gamma$ (256 numbers), sliced from the FiLM generator."),
             ("getitem", "beta", "β: shift", r"This layer's $\beta$ (256 numbers), sliced from the FiLM generator."),
             ("add", "one_plus_gamma", "1 + γ",
              r"$1 + \gamma$: the generator's last layer starts at zero, so each layer starts as 1×."),
             ("Linear", "W_h", "W h", FILM_LAYER_NOTES),
             ("mul", "times_1_plus_gamma", "× (1 + γ)", r"Scales each of the 256 channels of $W h$ by its $1 + \gamma$."),
             ("add", "plus_beta_GELU", "+ β, GELU", r"Shifts each channel by $\beta$, then applies GELU."),
             ("add", "plus_h_skip", "+ h (skip)",
              r"Adds the layer's input $h$ back: a residual layer, so it learns a change to $h$.")]
    kinds = [n.kind for n in nodes]
    if kinds != [kind for kind, _, _, _ in roles]:
        raise ValueError(f"FiLM layer trace changed ({kinds}); update name_film_layer")
    for node, (_, slug, label, notes) in zip(nodes, roles, strict=True):
        rename_node(graph, node.id, f"{slug}_{number}")
        node.label, node.notes = label, notes


def rename_node(graph: Any, old: str, new: str) -> None:
    """Change a traced node's id everywhere the graph refers to it: the node, its edges and its weights."""
    if any(n.id == new for n in graph.nodes):
        raise ValueError(f"node id {new!r} is already taken")
    for node in graph.nodes:
        if node.id == old:
            node.id = new
    for edge in graph.edges:
        edge.source = new if edge.source == old else edge.source
        edge.target = new if edge.target == old else edge.target
    if isinstance(graph.weights, dict) and old in graph.weights:
        graph.weights[new] = graph.weights.pop(old)


def build_system() -> neurolume.System:
    """The full pipeline: inputs, the two networks, the prior, the nearest-wall fields and the drag correction."""
    enc_state, flow_state = _load(ENCODER_PATH), _load(FLOW_PATH)
    n_in = len(enc_state["norm"]["shape"][0])
    enc_cfg = enc_state["config"]
    ae = MultiTaskShapeAE(n_in=n_in, latent=enc_cfg["latent"], hidden=enc_cfg["hidden"], n_alphas=len(PANEL_ALPHAS_DEG))
    ae.load_state_dict(enc_state["model"])
    flow_cfg = FlowTrainConfig.from_saved(flow_state["config"])
    norm = FlowNorm.from_dict(flow_state["norm"])
    n_feat, n_cond = len(norm.feat_mean), len(norm.cond_mean)
    flow = FiLMFlowNet(n_feat, n_cond, N_OUT, flow_cfg.width, flow_cfg.depth, flow_cfg.cond_hidden)
    flow.load_state_dict(flow_state["model"])
    used = [FEATURE_NAMES[c] for c in model_columns(flow_cfg, norm)]
    if not set(PRIOR_FEATURES) | set(NEAREST_WALL_FEATURES) <= set(used):
        raise ValueError("the flow model's inputs no longer match PRIOR_FEATURES and NEAREST_WALL_FEATURES; "
                         "update docs/architecture.py")
    latent, n_prior, n_wall = enc_cfg["latent"], len(PRIOR_FEATURES), len(NEAREST_WALL_FEATURES)
    n_mesh = len(BASE_FEATURE_NAMES) - n_prior

    system = neurolume.System("foilprint workflow")
    outline = system.block("outline", label="Airfoil outline", output_shape=[n_in],
                           description=f"{n_in // 2} wall points (x, y)")
    condition = system.block("condition", label="Flow condition", output_shape=[2],
                             description="Angle of attack, Reynolds number")
    mesh = system.block("mesh", label="CFD mesh", output_shape=[n_mesh],
                        description="~181k points: position, wall distance, normals")
    prior = system.block("prior", label="Physics prior", output_shape=[n_prior],
                         description="Panel method (300 a side) + law of the wall", notes=PRIOR_NOTES)
    nearest = system.block("nearest_wall", label="Nearest wall point", output_shape=[n_wall],
                           description="Normal, curvature, surface position, panel Cp and speed",
                           notes=NEAREST_WALL_NOTES)
    shape_ae = system.add("autoencoder", autoencoder_system(ae, n_in, latent), label="Shape autoencoder")
    flow_net = system.add("flow", flow_graph(flow, n_feat, n_cond), label="FiLM flow network")
    drag = system.block("gp", label="GP drag model", output_shape=[1],
                        description="Predicts pressure drag per airfoil", notes=GP_NOTES)
    projection = system.block("projection", label="Drag projection", output_shape=[3],
                              description="Smallest wall-Cp change to match it", notes=PROJECTION_NOTES)
    prediction = system.block("prediction", label="Prediction", input_shape=[3],
                              description="u, v, p at every mesh point (scored)", notes=OUTPUT_NOTES)

    system.connect(outline, shape_ae, label="wall points", to="encoder/input")
    system.connect(condition, shape_ae, label="AoA, log Re", to="loads_head/cond")
    system.connect(condition, prior, label="AoA, Re")
    system.connect(mesh, prior, label="mesh points")
    system.connect(condition, nearest, label="AoA")
    system.connect(mesh, nearest, label="mesh points")
    system.connect(mesh, flow_net, label=f"per point: x, y, wall distance, normals ({n_mesh})", to="features")
    system.connect(prior, flow_net, label=f"per point: panel u, v, Cp; y+; BL fraction ({n_prior})", to="features")
    system.connect(nearest, flow_net, label=f"per point: nearest-wall fields ({n_wall})", to="features")
    system.connect(shape_ae, flow_net, label=f"per case: z ({latent})", from_="z", to="cond")
    system.connect(condition, flow_net, label="per case: AoA, log Re (2)", to="cond")
    system.connect(shape_ae, drag, label=f"z ({latent})", from_="z")
    system.connect(condition, drag, label="AoA, log Re")
    system.connect(flow_net, projection, label="u, v, Cp")
    system.connect(drag, projection, label="pressure drag")
    system.connect(projection, prediction, label="u, v, p")
    return system


def run_architecture() -> Path:
    system = build_system()
    path = neurolume.export_html(system, path=OUT_PATH)
    print(f"wrote {path}")
    if OPEN_VIEWER:
        neurolume.show(system)
    return path


if __name__ == "__main__":
    run_architecture()
