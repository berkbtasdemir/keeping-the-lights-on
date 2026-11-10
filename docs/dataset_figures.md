# PowerGraph grids, operating states and explanation masks

Figures are generated from the raw graph-level MATLAB files by
[`scripts/plot_grids.py`](../scripts/plot_grids.py) (deterministic, `--seed 0`):

```bash
python scripts/plot_grids.py            # expects dataset/<grid>/<grid>/raw/*.mat
```

Paper references are to Varbella et al., *PowerGraph* ([arXiv:2402.02827v4](https://arxiv.org/abs/2402.02827)).

## What one graph is

Each graph is **one pre-outage operating state** (one of 500 loading conditions sampled from a yearly load curve)
**combined with one initial outage** (one to three lines from an outage list). The Cascades simulator then plays out
the cascade and reports the demand not served (DNS) and the lines that tripped (paper §2.2, A.3, Table 8).

- **Nodes** = buses. Features: `P_net` (net active power, generation − load), `S_net` (net apparent power), `V`
  (voltage magnitude).
- **Edges** = branches (lines and transformers), one per row of `blist.mat`. Features: `P_ij`, `Q_ij`
  (active/reactive flow), `X_ij` (reactance), `lr_ij` (line rating).
- All features in the raw files are **already normalized** (e.g. negative voltages and line ratings), so colour
  scales below are in normalized units, not MW or p.u.
- **Edge features describe the state before the outage.** `Ef.mat` and `Ef_nc.mat` are identical except that in
  `Ef.mat` the initially failed lines have all four features set to 0. Flows on the other lines are *not*
  recomputed after the outage.

## Topologies — `figures/grid_topologies.png`

![grid topologies](../figures/grid_topologies.png)

| grid | buses | branches | parallel branches | graphs |
|---|---|---|---|---|
| IEEE-24 | 24 | 38 | 4 | 21,500 |
| IEEE-39 | 39 | 46 | 0 | 28,000 |
| IEEE-118 | 118 | 186 | 7 | 122,500 |
| UK | 29 | 99 | 49 | 64,000 |

These counts match paper Table 1. The data has no bus coordinates, so the layout is Kamada-Kawai, not geographic.
A **parallel branch** is a second line (circuit) between the same two buses. It appears as a repeated bus pair in
`blist.mat` and is drawn as a separate arc. Each circuit has its own features and can trip independently. Parallel
branches are counted as extra circuits beyond the first, so:

- **UK:** 99 branches over 50 bus pairs. 49 pairs are double circuits and 1 is single (50 + 49 = 99).
- **IEEE-24:** 38 branches over 34 bus pairs. 4 are doubled: 15–21, 18–21, 19–20 and 20–23.

## Operating state — `figures/grid_operating_states.png`

![operating states](../figures/grid_operating_states.png)

Graph 0 of each grid. Node colour = `P_net` (red = net injection/generation, blue = net load); edge width = |`P_ij`|
from `Ef_nc.mat`.

## One graph, step by step — `figures/cascade_stages_ieee24_21238.png`

![cascade stages](../figures/cascade_stages_ieee24_21238.png)

1. **Intact grid:** all 38 lines are in service. The features describe this operating state.
2. **Initial outage:** lines 14 and 15 (bus 9–11 and bus 9–12) trip. The GNN input is the remaining 36 lines plus the
   pre-outage node and edge features. The model never sees what happens next.
3. **Cascade:** lines 10 → 13 → 6 → 1 trip in that order. These four lines are the explanation mask.
4. **Final state:** with 6 lines out, the grid splits into two islands. Buses 2, 4, 6, 7, 8 and 9 are cut off from
   the rest, and the demand that can no longer be served gives the DNS label (0.4164).

Draw other graphs with `--stages ieee24:21238 uk:33355 ...`.

## Initial outages and explanation masks

How to read the colours in the stage figure above:

- **Red dashed:** the initial outage. These lines are removed from `edge_index` and `edge_attr` by the loader. They
  are identified as the rows of `Ef.mat` that are all zero (the contingency fix from PR #13).
- **Coloured with numbered badges:** the cascading edges from `exp.mat`. These are the edges whose **explanation mask
  is 1** in the PyG `Data.edge_mask`. The array stores the edges **in failure order**, so the badge shows the step at
  which each line tripped (paper A.5). This is what makes temporal reconstruction possible.
- **Grey dotted:** lines out of service after they trip.
- **Grey solid:** lines that stay in service (mask 0).
- Lines that would pass through another bus in the layout are drawn bent around it, so every line visibly ends at its
  own two buses.

### How categories, DNS and masks relate

Checked on all four grids: the multiclass label is exactly determined by two facts, whether DNS > 0 and whether the
mask is non-empty. It agrees on 100% of graphs.

| | mask non-empty (cascade) | mask empty (no cascade) |
|---|---|---|
| **DNS > 0** | A | B |
| **DNS = 0** | C | D |

| grid | A | B | C | D |
|---|---|---|---|---|
| IEEE-24 | 15.89% | 4.27% | 0.13% | 79.71% |
| IEEE-39 | 0.55% | 8.41% | 0.45% | 90.59% |
| IEEE-118 | 0.01% | 5.08% | 0.94% | 93.97% |
| UK | 3.49% | 0.00% | 3.59% | 92.92% |

The shares match paper Table 3. Things to keep in mind:

- **Masks also exist for Category C**, not only A. The paper's explainability benchmark uses only Category A
  (§2.2, A.4: 3,416 / 154 / 11 / 2,236 explained graphs), but the loader sets `edge_mask` for every graph that has a
  cascade.
- **Cascades are short.** The average number of tripped lines per Category A graph is about half of paper Table 6's
  "avg no. cascading edges" (e.g. IEEE-24 1.2 vs 2.4). This is because the PyG loader
  (`code/dataset/powergrid.py`) stores every line twice, once in each direction, so `edge_mask` counts each tripped
  line twice.
- **IEEE-118 has only 11 Category A graphs**, so explanation or cascade analysis on it is very data-poor.
- **A DNS > 0 without a cascade (Category B)** means the initial outage alone (islanding or load shedding) caused the
  loss.

## Open questions (dataset analysis PR)

- DNS values are ≤ 1 although the file and the paper call it `dns_MW`. On IEEE-24, DNS × 2,850 MW (the system's total
  load) gives whole MW values (e.g. 0.04772 → 136 MW). This suggests DNS is a **fraction of total demand**. To be
  verified per grid.
- The normalization of node and edge features (which statistics were used, and whether `P_net` sign and scale are
  comparable across grids).

## Node and edge features — `figures/graph_features_ieee24.png`

![graph features](../figures/graph_features_ieee24.png)

One line of IEEE-24 (graph 0) in close-up: the line with the largest active power flow among the single-circuit
lines. The vectors show the real, normalized values that the GNN receives. Notation follows CS224W:
$G = (V, E)$, node features $\mathbf{x}_v \in \mathbb{R}^3$ stacked into $\mathbf{X} \in \mathbb{R}^{|V| \times 3}$,
edge features $\mathbf{e}_{uv} \in \mathbb{R}^4$, and one graph-level label $y_G$ (DNS).
