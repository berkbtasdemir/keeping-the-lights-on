"""Plot PowerGraph grid topologies, operating-state features and explanation masks.

Reads the raw MATLAB files (graph-level / cascading-failure data) directly, so it does not
depend on the processed PyG caches. Figures are written to ``figures/``.

Usage (from the repository root):
    python scripts/plot_grids.py                         # all grids, dataset/ as data root
    python scripts/plot_grids.py --grids ieee24 uk --data_root dataset --out_dir figures

Raw-data conventions (see docs/dataset_figures.md):
- blist.mat  ``bList``      (E, 2) 1-based bus indices; row k is edge k (parallel lines allowed)
- Bf.mat     ``B_f_tot``    per graph (N, 3): P_net, S_net, V (normalized)
- Ef.mat     ``E_f_post``   per graph (E, 4): P_ij, Q_ij, X_ij, line rating (normalized);
                             rows of initially failed lines are all zero
- Ef_nc.mat  ``E_f_kenza``  same as Ef but the initially failed lines keep their features
- exp.mat    ``explainations`` per graph: 1-based edge indices that tripped during the cascade,
                             in order of failure (None if no cascade)
- of_mc.mat  ``category``   one-hot over categories A, B, C, D (paper Table 2)
- of_reg.mat ``dns_MW``     demand not served (as provided; see PR B for units)
"""

import argparse
import os
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "ktlo-matplotlib")
)

import mat73
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.patches import ConnectionPatch, FancyArrowPatch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GRIDS = ["ieee24", "ieee39", "ieee118", "uk"]
GRID_TITLES = {
    "ieee24": "IEEE-24",
    "ieee39": "IEEE-39",
    "ieee118": "IEEE-118",
    "uk": "UK",
}
CATEGORIES = ["A", "B", "C", "D"]
CATEGORY_TEXT = {
    "A": "DNS > 0, cascade",
    "B": "DNS > 0, no cascade",
    "C": "DNS = 0, cascade",
    "D": "DNS = 0, no cascade",
}
LAYOUT_SEED = 0


@dataclass
class Grid:
    name: str
    edges: np.ndarray  # (E, 2) 0-based bus indices
    node_features: list  # per graph (N, 3)
    edge_features: list  # per graph (E, 4), outage rows zeroed
    edge_features_nc: list  # per graph (E, 4), outage rows kept
    explanations: (
        list  # per graph: 0-based edge indices in failure order (may be empty)
    )
    category: np.ndarray  # (G,) index into CATEGORIES
    dns: np.ndarray  # (G,)

    @property
    def num_nodes(self):
        return int(self.edges.max()) + 1

    @property
    def num_edges(self):
        return len(self.edges)

    def __len__(self):
        return len(self.dns)

    def outage_edges(self, i):
        """0-based indices of the initially failed lines (all-zero feature rows)."""
        return np.where((np.asarray(self.edge_features[i]) == 0).all(axis=1))[0]

    def cascade_edges(self, i):
        return self.explanations[i]


def load_grid(name, data_root):
    raw = Path(data_root) / name / name / "raw"

    def load(file, key):
        return mat73.loadmat(str(raw / file))[key]

    edges = np.asarray(load("blist.mat", "bList"), dtype=int) - 1
    explanations = [
        np.atleast_1d(np.asarray(e[0], dtype=int)) - 1
        if e[0] is not None
        else np.array([], dtype=int)
        for e in load("exp.mat", "explainations")
    ]
    category = np.array([int(np.argmax(c[0])) for c in load("of_mc.mat", "category")])
    return Grid(
        name=name,
        edges=edges,
        node_features=[
            np.asarray(b[0]).reshape(-1, 3) for b in load("Bf.mat", "B_f_tot")
        ],
        edge_features=[np.asarray(e[0]) for e in load("Ef.mat", "E_f_post")],
        edge_features_nc=[np.asarray(e[0]) for e in load("Ef_nc.mat", "E_f_kenza")],
        explanations=explanations,
        category=category,
        dns=np.asarray(load("of_reg.mat", "dns_MW"), dtype=float).ravel(),
    )


def check_grid(grid):
    """Sanity checks tying the figures to the raw files; returns a short summary dict."""
    assert all(len(f) == grid.num_nodes for f in grid.node_features)
    assert all(len(f) == grid.num_edges for f in grid.edge_features)
    has_cascade = np.array([len(e) > 0 for e in grid.explanations])
    dns_positive = grid.dns > 0
    expected = np.where(
        dns_positive, np.where(has_cascade, 0, 1), np.where(has_cascade, 2, 3)
    )
    return {
        "graphs": len(grid),
        "buses": grid.num_nodes,
        "branches": grid.num_edges,
        "parallel_branches": grid.num_edges
        - len({tuple(sorted(e)) for e in grid.edges}),
        "category_shares_%": {
            c: round(100 * float(np.mean(grid.category == k)), 2)
            for k, c in enumerate(CATEGORIES)
        },
        "category_matches_dns_and_mask_%": round(
            100 * float(np.mean(expected == grid.category)), 2
        ),
    }


def grid_layout(grid):
    graph = nx.Graph()
    graph.add_nodes_from(range(grid.num_nodes))
    graph.add_edges_from(map(tuple, grid.edges))
    pos = nx.kamada_kawai_layout(graph)
    return separate_buses(pos, min_dist=2.5 * overlap_threshold(grid))


def separate_buses(pos, min_dist, iterations=200):
    """Deterministically push apart buses closer than ``min_dist`` (fraction of layout extent),
    so no two bus markers overlap and every edge can be routed clear of other buses."""
    nodes = sorted(pos)
    xy = np.array([pos[n] for n in nodes], dtype=float)
    target = min_dist * np.ptp(xy, axis=0).max()
    for _ in range(iterations):
        diff = xy[:, None, :] - xy[None, :, :]
        dist = np.linalg.norm(diff, axis=2) + np.eye(len(xy))
        overlap = np.clip(target - dist, 0, None)
        np.fill_diagonal(overlap, 0)
        if not overlap.any():
            break
        xy += 0.5 * (overlap[:, :, None] * diff / dist[:, :, None]).sum(axis=1)
    return {n: xy[i] for i, n in enumerate(nodes)}


# min distance (fraction of layout extent) between a drawn edge and a non-endpoint bus:
# about one bus-marker radius at the figure sizes used; smaller for large grids (smaller markers, see draw_grid)
OVERLAP_THRESHOLD = 0.04


def overlap_threshold(grid):
    return OVERLAP_THRESHOLD if grid.num_nodes <= 40 else OVERLAP_THRESHOLD / 4


_CURVATURE_CACHE = {}


def _layout_array(grid, pos):
    return np.array([pos[n] for n in range(grid.num_nodes)], dtype=float)


def curve_points(a, b, rad, n=41):
    """Points on matplotlib's ``arc3,rad=rad`` curve from a to b (quadratic Bezier).

    arc3 places the control point at mid + rad * (dy, -dx); this is exact in data coordinates
    because every axis uses ``set_aspect("equal")``.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    control = (a + b) / 2 + rad * np.array([d[1], -d[0]])
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 2 * a + 2 * (1 - t) * t * control + t**2 * b


def _clearance(points, xy, endpoints, scale):
    """Smallest distance from a sampled curve to any bus other than its endpoints."""
    others = np.delete(xy, list(endpoints), axis=0)
    return (
        np.min(np.linalg.norm(points[:, None, :] - others[None, :, :], axis=2)) / scale
    )


def edge_curvatures(grid, pos):
    """One arc3 ``rad`` per edge: spread parallel circuits apart and bend any edge that would
    otherwise pass through (and visually connect to) a bus that is not one of its endpoints."""
    key = (grid.name, id(pos))
    if key in _CURVATURE_CACHE:
        return _CURVATURE_CACHE[key]
    xy = _layout_array(grid, pos)
    scale = np.ptp(xy, axis=0).max()
    threshold = overlap_threshold(grid)
    parallel = defaultdict(list)
    for k, (u, v) in enumerate(grid.edges):
        parallel[tuple(sorted((u, v)))].append(k)
    rads = np.zeros(grid.num_edges)
    for ks in parallel.values():
        for j, k in enumerate(ks):
            rads[k] = 0.0 if len(ks) == 1 else 0.25 * (j - (len(ks) - 1) / 2)
    for k, (u, v) in enumerate(grid.edges):
        base = rads[k]
        if _clearance(curve_points(xy[u], xy[v], base), xy, (u, v), scale) >= threshold:
            continue
        candidates = [
            base + s * r for r in (0.15, 0.25, 0.35, 0.5, 0.7) for s in (1, -1)
        ]
        clearances = [
            _clearance(curve_points(xy[u], xy[v], r), xy, (u, v), scale)
            for r in candidates
        ]
        ok = [r for r, c in zip(candidates, clearances) if c >= threshold]
        rads[k] = ok[0] if ok else candidates[int(np.argmax(clearances))]
    _CURVATURE_CACHE[key] = rads
    return rads


def check_layout(grid, pos):
    """Return (#edges bent to avoid buses, #edges still passing through a non-endpoint bus)."""
    xy = _layout_array(grid, pos)
    scale = np.ptp(xy, axis=0).max()
    rads = edge_curvatures(grid, pos)
    is_parallel = np.array(
        [
            sum(tuple(sorted(e)) == tuple(sorted(f)) for f in grid.edges) > 1
            for e in grid.edges
        ]
    )
    bent = int(np.sum((rads != 0) & ~is_parallel))
    overlaps = sum(
        _clearance(curve_points(xy[u], xy[v], rads[k]), xy, (u, v), scale)
        < overlap_threshold(grid)
        for k, (u, v) in enumerate(grid.edges)
    )
    return bent, int(overlaps)


def draw_grid(
    ax,
    grid,
    pos,
    edge_colors="#9aa0a6",
    edge_widths=1.2,
    edge_styles="solid",
    node_colors="#3c4043",
    node_size=None,
    node_cmap=None,
    node_norm=None,
    labels=None,
    zorders=None,
):
    """Draw every branch (parallel lines as separate arcs) and every bus.

    Per-edge arguments can be scalars or sequences of length E.
    """

    def per_edge(value):
        return (
            value if isinstance(value, (list, np.ndarray)) else [value] * grid.num_edges
        )

    edge_colors, edge_widths = per_edge(edge_colors), per_edge(edge_widths)
    edge_styles, zorders = (
        per_edge(edge_styles),
        per_edge(zorders if zorders is not None else 1),
    )
    rads = edge_curvatures(grid, pos)
    for k, (a, b) in enumerate(grid.edges):
        ax.add_patch(
            FancyArrowPatch(
                pos[a],
                pos[b],
                arrowstyle="-",
                connectionstyle=f"arc3,rad={rads[k]}",
                color=edge_colors[k],
                linewidth=edge_widths[k],
                linestyle=edge_styles[k],
                zorder=zorders[k],
                shrinkA=0,
                shrinkB=0,
            )
        )
    if node_size is None:
        node_size = 140 if grid.num_nodes <= 40 else 40
    xy = np.array([pos[n] for n in range(grid.num_nodes)])
    scatter = ax.scatter(
        xy[:, 0],
        xy[:, 1],
        s=node_size,
        c=node_colors,
        cmap=node_cmap,
        norm=node_norm,
        edgecolors="white",
        linewidths=0.8,
        zorder=5,
    )
    if labels is None:
        labels = grid.num_nodes <= 40
    if labels:
        for n in range(grid.num_nodes):
            ax.text(
                *pos[n],
                str(n + 1),
                fontsize=5.5,
                color="white",
                ha="center",
                va="center",
                zorder=6,
            )
    ax.set_aspect("equal")
    ax.axis("off")
    ax.margins(0.06)
    return scatter


def plot_topologies(grids, layouts, out_dir):
    fig, axes = plt.subplots(1, len(grids), figsize=(4.2 * len(grids), 4.6))
    axes = np.atleast_1d(axes)
    for ax, grid in zip(axes, grids):
        draw_grid(ax, grid, layouts[grid.name])
        info = check_grid(grid)
        par = (
            f", {info['parallel_branches']} parallel"
            if info["parallel_branches"]
            else ""
        )
        ax.set_title(
            f"{GRID_TITLES[grid.name]}\n{grid.num_nodes} buses, {grid.num_edges} branches{par}\n"
            f"{len(grid):,} graphs",
            fontsize=10,
        )
    fig.suptitle("PowerGraph grid topologies", fontsize=11)
    fig.tight_layout()
    path = out_dir / "grid_topologies.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def plot_operating_states(grids, layouts, out_dir, graph_index=0):
    """Node colour = P_net, edge width = |P_ij| for one pre-outage operating state per grid."""
    fig, axes = plt.subplots(1, len(grids), figsize=(4.2 * len(grids), 5.0))
    axes = np.atleast_1d(axes)
    for ax, grid in zip(axes, grids):
        p_net = grid.node_features[graph_index][:, 0]
        flows = np.abs(grid.edge_features_nc[graph_index][:, 0])
        widths = 0.4 + 4.0 * flows / max(flows.max(), 1e-12)
        bound = max(np.abs(p_net).max(), 1e-12)
        sc = draw_grid(
            ax,
            grid,
            layouts[grid.name],
            edge_widths=widths,
            edge_colors="#80868b",
            node_colors=p_net,
            node_cmap="coolwarm",
            node_norm=TwoSlopeNorm(0, -bound, bound),
        )
        ax.set_title(f"{GRID_TITLES[grid.name]} (graph {graph_index})", fontsize=10)
        cb = fig.colorbar(sc, ax=ax, orientation="horizontal", fraction=0.05, pad=0.02)
        cb.set_label(r"$P_{\mathrm{net}}$", fontsize=9)
        cb.ax.tick_params(labelsize=7)
    fig.suptitle(
        "Pre-outage operating state",
        fontsize=11,
    )
    fig.tight_layout()
    path = out_dir / "grid_operating_states.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def draw_order_badge(ax, grid, layout, k, step, color):
    """Failure-order number at the midpoint of edge k."""
    u, v = grid.edges[k]
    rad = edge_curvatures(grid, layout)[k]
    mid = curve_points(layout[u], layout[v], rad, n=3)[1]  # midpoint of the drawn curve
    small = grid.num_nodes > 40
    ax.text(
        *mid,
        str(step),
        fontsize=5 if small else 7,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=7,
        bbox=dict(
            boxstyle="circle,pad=0.15",
            fc="white",
            ec=color,
            lw=1,
            alpha=0.6 if small else 0.85,
        ),
    )


def plot_cascade_stages(grid, layout, out_dir, i):
    """One graph as four stages: intact grid -> initial outage (GNN input) -> cascade -> final islands."""
    outage, cascade = grid.outage_edges(i), grid.cascade_edges(i)
    order_cmap = plt.get_cmap("plasma_r")
    order_norm = Normalize(1, max(len(cascade), 2))
    normal = ("#9aa0a6", 1.4, "solid", 1)
    ghost = ("#bdc1c6", 1.0, (0, (1, 2)), 0)  # out of service: grey dotted

    def edge_style(stage):
        style = [normal] * grid.num_edges
        if stage == 1:
            return [list(t) for t in zip(*style)]
        for k in outage:  # dashed red when it trips, grey dotted once out of service
            style[k] = ("#d93025", 2.6, (0, (3, 2)), 3) if stage == 2 else ghost
        for step, k in enumerate(cascade, start=1):
            if stage == 3:
                style[k] = (order_cmap(order_norm(step)), 3.4, "solid", 4)
            elif stage == 4:
                style[k] = ghost
        return [list(t) for t in zip(*style)]

    # islands after removing outage + cascade lines (parallel lines kept as separate edges)
    removed = set(outage) | set(cascade)
    remaining = nx.MultiGraph()
    remaining.add_nodes_from(range(grid.num_nodes))
    remaining.add_edges_from(
        tuple(e) for k, e in enumerate(grid.edges) if k not in removed
    )
    islands = sorted(nx.connected_components(remaining), key=len, reverse=True)
    island_colors = ["#1a73e8", "#e37400", "#188038", "#9334e6", "#d01884", "#5f6368"]
    node_island = np.zeros(grid.num_nodes, dtype=int)
    for j, comp in enumerate(islands):
        node_island[list(comp)] = j
    node_colors_final = [
        island_colors[min(j, len(island_colors) - 1)] for j in node_island
    ]

    fmt = lambda ks: ", ".join(str(k + 1) for k in ks)
    in_service = grid.num_edges - len(outage)
    titles = [
        (f"① Original grid\n{grid.num_edges} lines in service"),
        (f"② Initial outage\n{len(outage)} line{'s' if len(outage) > 1 else ''} trip"),
        (f"③ Cascade\n{' → '.join(str(k + 1) for k in cascade) or 'none'}\n"),
        (
            f"④ Final state\nDNS = {grid.dns[i]:.4g}, Category = {CATEGORIES[grid.category[i]]}"
        ),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(17.6, 5.2))
    for stage, (ax, title) in enumerate(zip(axes, titles), start=1):
        colors, widths, styles, zorders = edge_style(stage)
        draw_grid(
            ax,
            grid,
            layout,
            edge_colors=colors,
            edge_widths=widths,
            edge_styles=styles,
            zorders=zorders,
            node_colors=node_colors_final if stage == 4 else "#5f6368",
        )
        if stage == 3:
            for step, k in enumerate(cascade, start=1):
                draw_order_badge(
                    ax, grid, layout, k, step, order_cmap(order_norm(step))
                )
        ax.set_title(title, fontsize=9)
    for j, comp in enumerate(islands[:2] if len(islands) > 1 else []):
        axes[3].text(
            0.5,
            -0.02 - 0.05 * j,
            f"island {j + 1}: buses {', '.join(str(n + 1) for n in sorted(comp))}",
            transform=axes[3].transAxes,
            ha="center",
            va="top",
            fontsize=7,
            color=island_colors[j],
        )
    fig.suptitle(
        f"{GRID_TITLES[grid.name]} graph {i}",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1), w_pad=3)
    path = out_dir / f"cascade_stages_{grid.name}_{i}.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


NODE_FEATURES = [
    (r"$P_{\mathrm{net}}$", "net active power"),
    (r"$S_{\mathrm{net}}$", "net apparent power"),
    (r"$V$", "voltage magnitude"),
]
EDGE_FEATURES = [
    (r"$P_{uv}$", "active power flow"),
    (r"$Q_{uv}$", "reactive power flow"),
    (r"$X_{uv}$", "line reactance"),
    (r"$lr_{uv}$", "line rating"),
]


def draw_column_vectors(ax, x0, y_top, names, columns, row_labels, row_h=0.075, col_w=0.15):
    """Draw one or more column vectors side by side with manual brackets and shared row labels (mathtext only)."""
    n = len(columns[0])
    height = n * row_h
    for j, (name, values) in enumerate(zip(names, columns)):
        cx = x0 + j * (col_w + 0.06)
        ax.text(cx + col_w / 2, y_top + 0.035, name, ha="center", va="bottom", fontsize=12)
        for i, val in enumerate(values):
            ax.text(cx + col_w / 2, y_top - (i + 0.5) * row_h, f"${val:+.3f}$", ha="center", va="center", fontsize=10)
        for side, sx in ((1, cx), (-1, cx + col_w)):  # [ and ]
            ax.plot([sx + side * 0.012, sx, sx, sx + side * 0.012], [y_top, y_top, y_top - height, y_top - height],
                    color="#3c4043", lw=1.1, solid_capstyle="butt")
    lx = x0 + len(columns) * (col_w + 0.06) - 0.02
    for i, (symbol, text) in enumerate(row_labels):
        y = y_top - (i + 0.5) * row_h
        ax.text(lx, y, symbol, ha="left", va="center", fontsize=10)
        ax.text(lx + 0.11, y, text, ha="left", va="center", fontsize=8.5, color="#5f6368")


def plot_feature_explainer(grid, layout, out_dir, graph_index=0):
    """Zoom into one line of a real graph and spell out its node/edge feature vectors."""
    x = grid.node_features[graph_index]
    e = grid.edge_features_nc[graph_index]
    pairs = [tuple(sorted(p)) for p in grid.edges]
    single = [k for k, p in enumerate(pairs) if pairs.count(p) == 1]
    k = max(single, key=lambda k: abs(e[k, 0]))  # single-circuit line with the largest |P_uv|
    u, v = grid.edges[k]
    bound = np.abs(x[:, 0]).max()
    cmap, norm = plt.get_cmap("coolwarm"), TwoSlopeNorm(0, -bound, bound)

    fig = plt.figure(figsize=(16, 5.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 0.8, 1.35], wspace=0.05)
    ax_grid, ax_zoom, ax_mat = (fig.add_subplot(gs[0, i]) for i in range(3))

    # left: full grid with the focus line highlighted
    colors = ["#c4c7c5"] * grid.num_edges
    widths = [1.2] * grid.num_edges
    colors[k], widths[k] = "#202124", 3.0
    node_colors = ["#c4c7c5"] * grid.num_nodes
    node_colors[u], node_colors[v] = cmap(norm(x[u, 0])), cmap(norm(x[v, 0]))
    draw_grid(ax_grid, grid, layout, edge_colors=colors, edge_widths=widths, node_colors=node_colors)
    pu, pv = np.asarray(layout[u]), np.asarray(layout[v])
    pad = 0.09 * np.ptp(_layout_array(grid, layout), axis=0).max()
    lo, hi = np.minimum(pu, pv) - pad, np.maximum(pu, pv) + pad
    ax_grid.add_patch(plt.Rectangle(lo, *(hi - lo), fill=False, ec="#5f6368", lw=1, ls="--", zorder=8))

    # middle: zoom on u -(u,v)- v
    ax_zoom.set_xlim(-0.35, 1.35)
    ax_zoom.set_ylim(-0.6, 1.0)
    ax_zoom.set_aspect("equal")
    ax_zoom.axis("off")
    ax_zoom.add_patch(plt.Rectangle((-0.33, -0.05), 1.66, 0.75, fill=False, ec="#5f6368", lw=1, ls="--"))
    ax_zoom.plot([0, 1], [0.35, 0.35], color="#202124", lw=3.0, zorder=1)
    for px, n, name in ((0, u, "u"), (1, v, "v")):
        ax_zoom.scatter(px, 0.35, s=1500, color=cmap(norm(x[n, 0])), edgecolors="white", linewidths=1.5, zorder=2)
        ax_zoom.text(px, 0.35, f"${name}$", ha="center", va="center", fontsize=15, zorder=3)
        ax_zoom.text(px, 0.12, f"bus {n + 1}", ha="center", va="top", fontsize=9, color="#5f6368")
    ax_zoom.text(0.5, 0.42, r"$(u,v)$", ha="center", va="bottom", fontsize=12)
    ax_zoom.text(0.5, 0.28, f"line {k + 1}", ha="center", va="top", fontsize=9, color="#5f6368")
    for corner_grid, corner_zoom in (((lo[0], hi[1]), (-0.33, 0.70)), ((lo[0], lo[1]), (-0.33, -0.05))):
        fig.add_artist(ConnectionPatch(corner_grid, corner_zoom, "data", "data", axesA=ax_grid, axesB=ax_zoom,
                                       color="#9aa0a6", lw=0.8, ls="--"))
    notation = "\n".join([
        rf"$G = (V, E)$,   $|V| = {grid.num_nodes}$,   $|E| = {grid.num_edges}$",
        r"$\mathbf{x}_v \in \mathbb{R}^{3}$,   $\mathbf{X} \in \mathbb{R}^{|V| \times 3}$",
        r"$\mathbf{e}_{uv} \in \mathbb{R}^{4}$,   $\mathbf{E} \in \mathbb{R}^{|E| \times 4}$",
        r"$y_G = \mathrm{DNS}$",
    ])
    ax_zoom.text(0.5, -0.22, notation, ha="center", va="top", fontsize=10.5, linespacing=1.7,
                 bbox={"boxstyle": "round,pad=0.6", "fc": "#f8f9fa", "ec": "#dadce0"})

    # right: feature vectors
    ax_mat.set_xlim(0, 1)
    ax_mat.set_ylim(0, 1)
    ax_mat.axis("off")
    draw_column_vectors(ax_mat, 0.04, 0.86, [r"$\mathbf{x}_u$", r"$\mathbf{x}_v$"], [x[u], x[v]], NODE_FEATURES)
    draw_column_vectors(ax_mat, 0.04, 0.42, [r"$\mathbf{e}_{uv}$"], [e[k]], EDGE_FEATURES)

    fig.suptitle(f"{GRID_TITLES[grid.name]} graph features", fontsize=12)
    path = out_dir / f"graph_features_{grid.name}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--grids", nargs="+", default=GRIDS, choices=GRIDS)
    parser.add_argument("--data_root", default=str(PROJECT_ROOT / "dataset"))
    parser.add_argument("--out_dir", default=str(PROJECT_ROOT / "figures"))
    parser.add_argument(
        "--stages",
        nargs="*",
        default=["ieee24:21238"],
        metavar="GRID:INDEX",
        help="graphs to draw as a 4-stage outage→cascade figure",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    grids = []
    for name in args.grids:
        print(f"Loading {name} ...", flush=True)
        grids.append(load_grid(name, args.data_root))
        print(f"  {check_grid(grids[-1])}", flush=True)
    layouts = {g.name: grid_layout(g) for g in grids}
    for g in grids:
        bent, overlaps = check_layout(g, layouts[g.name])
        print(
            f"  {g.name} layout: {bent} edges bent around buses, {overlaps} edge-bus overlaps remaining"
        )
        assert overlaps == 0, (
            f"{g.name}: {overlaps} edges still pass through a non-endpoint bus"
        )

    print(plot_topologies(grids, layouts, out_dir))
    print(plot_operating_states(grids, layouts, out_dir))
    for grid in grids:
        if grid.name == "ieee24":
            print(plot_feature_explainer(grid, layouts[grid.name], out_dir))
    for spec in args.stages:
        name, index = spec.split(":")
        grid = next((g for g in grids if g.name == name), None)
        if grid is not None:
            print(plot_cascade_stages(grid, layouts[name], out_dir, int(index)))


if __name__ == "__main__":
    main()
