# Neurolume improvements: usability issues found in real use

A brief for whoever works on [neurolume](https://github.com/Freddie-Ellis/neurolume) next. Every issue here was
hit while drawing one real project: foilprint, a 2D airfoil CFD surrogate built from two PyTorch networks plus
non-network steps. The script that drew it is `docs/architecture.py` in the foilprint repo. Read that file
first: it shows each workaround in context.

**Versions:** neurolume 0.1.6, torch 2.14.1, pydantic 2.14.4, Python 3.12.4, Windows 11, viewed in Chromium.

**The models.** Both are plain `nn.Module`s with a hand-written `forward`.

- **A FiLM-conditioned residual MLP**, `forward(features, cond)`:
  - a FiLM generator MLP maps `cond` to a `(B, depth, 2, 1, width)` tensor of (γ, β);
  - each of 6 layers computes `h + gelu((1 + γ_i) * W_i h + β_i)`.
- **A multi-task autoencoder**, `forward(shape, cond) -> dict`:
  - an encoder makes `z`, and four heads read it: a decoder, a NACA head whose 7 outputs are sliced into three
    parts, a panel-lift head, and a loads head on `cat([z, cond])`;
  - only `z` is used downstream; the heads feed a training loss.

**What the user wanted:** "a diagram that simply shows the workflow and how the entire model architecture
works", where each box and input says what it is.

Priorities: **P1** blocks a clean diagram of an ordinary custom model; **P2** costs real time or misleads;
**P3** polish.

---

## P1. Tensor operations in a custom `forward` become loose nodes

**Repro**

```python
class FiLMNet(nn.Module):
    def __init__(self, n_in=12, n_cond=18, width=256, depth=6):
        super().__init__()
        self.depth, self.width = depth, width
        self.inp = nn.Linear(n_in, width)
        self.layers = nn.ModuleList(nn.Linear(width, width) for _ in range(depth))
        self.film = nn.Sequential(nn.Linear(n_cond, 128), nn.GELU(), nn.Linear(128, 2 * width * depth))
        self.out = nn.Linear(width, 4)

    def forward(self, x, cond):
        film = self.film(cond).view(-1, self.depth, 2, 1, self.width)
        h = F.gelu(self.inp(x))
        for i, layer in enumerate(self.layers):
            h = h + F.gelu((1 + film[:, i, 0]) * layer(h) + film[:, i, 1])
        return self.out(h)

neurolume.show(FiLMNet(), [(1, 12), (18,)])
```

**Observed.** Every `getitem`, `view`, `mul` and `add` from `torch.fx` is its own node at the top level: about 30
loose nodes and a dense web of `6 × 2 × 1 × 256` edges. The six layers aren't visible as layers. The user's
verdict was "a lot of random shit".

**Expected.** Six cards, "layers.0" to "layers.5", each holding its Linear plus the slicing and arithmetic that
belong to it.

**Workaround used.** A second module (`FlowNetView`) that shares the trained parameters but moves each layer's
slicing and arithmetic into its own `FiLMBlock` submodule. fx scopes those operations to the block, and
`group_submodules` then groups them. This works, but users shouldn't have to restructure their model to draw it.

**Suggested fix (pick one or combine):**

1. **Fold parameter-free operations into a neighbouring module.** Attach `getitem`, `view` / `reshape`,
   elementwise `add` / `mul` / `sub` and `cat` / `stack` to the nearest parametrised consumer or producer,
   shown inside its card and expandable. This extends `fold_activations_into_layers` to arithmetic.
2. **Infer groups from loop structure.** When fx shows repeated identical subgraphs around
   `self.layers[i]`, group each repetition as "layers.i".
3. **Give users a grouping hook without rewriting the model**, for example
   `with neurolume.scope("FiLM layer {i}"):` inside `forward`, or a decorator on a helper method. It would be a
   no-op outside tracing.

**Acceptance.** The repro above draws as `inp`, `film`, six layer cards and `out`, with no top-level `getitem`,
`mul` or `add` nodes.

## P1. Labels set on nodes are ignored inside a group's detail view

**Repro.** Build a graph with `neurolume.to_graph(model, sample)`, set `node.label` (for example
`"gamma_1"`, `"Scale: (1 + gamma) W h"`) and `group.label`, then `System.add(name, graph)` and export.

**Observed.**
- The overview and the "Levels" tree use the new group labels.
- Opening a group still titles its columns with node ids or types: "Input", "getitem", "getitem_1",
  "linear", "mul".
- `add` nodes are drawn as small "+" circles with no label at all.

**Expected.** The detail view uses `node.label` wherever it names a node, and shows the id only when no label was
set.

**Acceptance.** Relabel every node of one group; opening that group shows only the new labels.

## P1. Model inputs and outputs can't be named meaningfully

**Observed.**
- **Input nodes.** A model's inputs appear as "Input" with only a shape ("Input 1 × 12", "Input 18"). The user
  had to infer what each carries from its size. Even after `node.label` was set on the input nodes, their
  card title stayed "Input"; the label only appeared on the outgoing edge.
- **Outputs.** A model whose `forward` returns a dict has one exit called "output". `System.connect(...,
  from_="z")` fails with `from_='z' is not one of 'encoder''s names: output`.

**Expected.**
- **Input titles:** default to the `forward` parameter names (`x`, `cond`), which the adapter already knows,
  since `to=` accepts them.
- **Input descriptions:** settable, e.g. `system.add(..., inputs={"features": "Point features: x, y, wall
  distance, ...", "cond": "z, AoA, log Re"})`, or by honouring `node.label` / `node.notes` on input nodes.
- **Per-dimension names:** optional, e.g. `feature_names=FEATURE_NAMES`, shown on hover over an input's units.
- **Outputs:** exits for dict outputs are named by key, and tuple outputs by index, so `from_="z"` works.

**Acceptance.**
- An input relabelled through the API shows its label as the card title.
- `from_="z"` connects from the dict key `z`.

## P2. Training-only branches have no representation

**Observed.**
- In a multi-task autoencoder only `z` is used downstream, but the decoder and heads all ran into the
  model's output node. They looked like outputs, and the user had to point out they're only used in the loss.
- Computing a loss inside `forward` to draw it there makes its final `add` a dangling exit ("add_2"),
  which triggers a "several outputs" warning on every link.
- Drawing the loss itself (slicing the targets, subtracting, squaring, taking means) adds about 22 more loose
  nodes.

**Expected.** A first-class way to mark a branch as training-only, for example a `training_only=["decoder",
"naca_head", "loss"]` option. The viewer would draw such a branch dashed, or dimmed, ending in a loss
node, never at the model's output.

**Acceptance.**
- The autoencoder draws with `z` as its only output.
- The heads appear as a dashed branch into a "loss" node.
- No warnings on linking.

**Workaround used.**
- A view module whose `forward` returns only `z` and calls a `MultiTaskLoss` submodule.
- That submodule is built from four `nn.MSELoss` modules, which fx treats as leaves, so each draws as one node.
- `from_="output"` on every link.

## P2. Multi-input models: the sample format isn't documented

Passing a list of shapes, `sample=[(1, 12), (18,)]`, works for a model whose `forward` takes two tensors. I
found it only by reading `adapters/torch_adapter.py` (`_is_shapes`, `_as_inputs`). Every README example has a
single input.

**Fix.** Document it in the README with a two-input example. Also document that `System.connect(to=...)` names
the `forward` parameters, and that the "several inputs" warning means `to=` is needed.

## P2. Overview: labels collide and get truncated

**Observed.**
- **Collisions:** with about 10 blocks and about 13 labelled links (the diagram the user asked for), at a
  1400 × 860 viewport and the default zoom, link labels overlap each other and the cards.
- **Duplicates:** three links from one source ("Flow condition") each repeat the label "AoA, log Re" at
  nearly the same spot.
- **Truncation:** card titles are cut off ("Airfoil …", "Flow condit…", "Decoder (trainin…",
  "Multi-task loss (…").

**Expected.**
- Label placement avoids collisions (along the edge, or hidden until hover at low zoom).
- Parallel edges from one source share one label.
- Card titles wrap to two lines before truncating, and the full title shows on hover.

**Acceptance.** The foilprint overview (`python docs/architecture.py`, open `docs/architecture.html`) has no
overlapping labels at 1400 × 860, and every card title is fully readable or wraps.

## P2. Exported HTML is too large for some viewers

**Observed.** About 1.08 million parameters exported to a 7 MB HTML file. The Claude app's browser pane
refused to open it from disk (2 MB limit), so I had to serve it over localhost.

**Fix.**
- An `export_html(..., weights=False)` or `max_weight_lines=` option to drop or thin the embedded weight
  samples.
- Compress the embedded graph (for example gzip plus base64, decompressed in the browser).
- Print the file size on export.

## P2. Nested systems: issues found after restructuring around them

Nested `System`s (README example 3) were what finally made the diagram readable. Each model became a
sub-system of networks plus plain blocks: the loss became a block, and the six FiLM layers one block with the
formula in its notes. That restructuring surfaced five more issues:

1. **An internal node that also feeds other nodes can't be an exit.**
   - Exits are only nodes that feed nothing inside the sub-system. The autoencoder's encoder feeds four heads,
     so `from_="encoder"` fails with `is not one of 'autoencoder''s names: loss`.
   - **Workaround:** a dummy block ("z: shape code") for the encoder to feed.
   - **Fix:** let `from_` name any node or component, and expose the internal output named in `from_` as an exit.
2. **A bare `nn.Linear` added as a network shows "1 layers · 0 params" on its card.** The total in the header
   counts it correctly. The same layer wrapped in `nn.Sequential` shows 1.0K. The card's count probably
   sums only child modules.
3. **Blocks can't carry a parameter count.** A block standing for real layers (the six FiLM layers, 394,752
   parameters) is left out of every header total, which then under-reports the model (683,820 shown against
   1,078,572 real). **Fix:** `block(..., param_count=...)`; `GraphNode` already has the field.
4. **Long block descriptions and titles overlap on the card.** A description like
   "h + GELU((1 + gamma) W h + beta)" runs into the shape text and the "Notes" footer, and the title is cut off
   ("6 residual FiLM layers (39…").
5. **The entry and exit names inside nested systems aren't documented.** They take the form
   `"component/input"`, `"loads_head/cond"` and `"output_layer/output"`. The error message lists the
   valid names, which helps, but the README never mentions them.

## P3. Smaller issues

- **Batch dimension in labels.** A per-point network traced with `sample=[(1, 12), ...]` is labelled
  "1 × 12 → 1 × 4". The extra point dimension (1) reads like a batch size. An option to name dimensions,
  for example `dims=("points", "features")`, would make shapes self-explaining.
- **Blocks without shapes show a stray "—"**, for example "Training only; shapes z —" on a block given only a
  description.
- **Group ids become labels by default** ("blocks.0", "naca_head"). Converting module paths to readable
  defaults ("Blocks 0", "NACA head") would help when no label is given.

---

## Suggested order of work

1. Fold operations into modules, plus the grouping hook (P1). This removes the need for view modules.
2. Use `node.label` everywhere (P1).
3. Name inputs and dict or tuple outputs (P1).
4. Training-only branches (P2).
5. Fix overview label layout (P2).
6. Export size; multi-input docs (P2).
7. The P3 items.

For each, add a regression test that builds the repro model above (or `docs/architecture.py`'s models) and
asserts on the graph: node counts at the top level, labels used, exit names. Visual changes also need a
screenshot check in a browser at about 1400 × 860.
