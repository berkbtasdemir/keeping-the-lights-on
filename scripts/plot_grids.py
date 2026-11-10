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
from itertools import pairwise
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
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch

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
    return nx.kamada_kawai_layout(graph)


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
    parallel = defaultdict(list)
    for k, (u, v) in enumerate(grid.edges):
        parallel[tuple(sorted((u, v)))].append(k)
    for (u, v), ks in parallel.items():
        for j, k in enumerate(ks):
            rad = 0.0 if len(ks) == 1 else 0.25 * (j - (len(ks) - 1) / 2)
            a, b = grid.edges[k]
            ax.add_patch(
                FancyArrowPatch(
                    pos[a],
                    pos[b],
                    arrowstyle="-",
                    connectionstyle=f"arc3,rad={rad}",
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
    fig.suptitle("PowerGraph grid topologie", fontsize=11)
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
        cb.set_label("P_net (normalized)", fontsize=8)
        cb.ax.tick_params(labelsize=7)
    fig.suptitle(
        "Pre-outage operating state: node colour = net active power P_net (gen − load),\n"
        "edge width = |active power flow P_ij| (Ef_nc, normalized units as provided)",
        fontsize=11,
    )
    fig.tight_layout()
    path = out_dir / "grid_operating_states.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def ordinal(n):
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def pick_examples(grid, rng, n_cascade=3):
    """Pick Category A graphs with the longest cascades (ties broken randomly) + one contrast graph."""
    cat_a = np.where(grid.category == 0)[0]
    lengths = np.array([len(grid.explanations[i]) for i in cat_a])
    order = np.lexsort((rng.random(len(cat_a)), -lengths))
    chosen = []
    for i in cat_a[order]:  # prefer distinct cascade sets for variety
        if all(set(grid.explanations[i]) != set(grid.explanations[j]) for j in chosen):
            chosen.append(int(i))
        if len(chosen) == n_cascade:
            break
    for contrast_cat in (
        2,
        1,
        3,
    ):  # C (cascade, no DNS) is most instructive, then B, then D
        pool = np.where(grid.category == contrast_cat)[0]
        if len(pool):
            chosen.append(int(rng.choice(pool)))
            break
    return chosen


def draw_order_badge(ax, grid, layout, k, step, color):
    """Failure-order number at the midpoint of edge k."""
    u, v = grid.edges[k]
    mid = (np.asarray(layout[u]) + np.asarray(layout[v])) / 2
    small = grid.num_nodes > 40
    ax.text(
        *mid,
        str(step),
        fontsize=5 if small else 7,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=7,
        bbox=dict(boxstyle="circle,pad=0.15", fc="white", ec=color, lw=1, alpha=0.6 if small else 0.85),
    )


def plot_cascade_stages(grid, layout, out_dir, i):
    """One graph as four stages: intact grid -> initial outage (GNN input) -> cascade -> final islands."""
    outage, cascade = grid.outage_edges(i), grid.cascade_edges(i)
    order_cmap = plt.get_cmap("plasma_r")
    order_norm = Normalize(1, max(len(cascade), 2))
    ghost = ("#dadce0", 0.9, (0, (1, 2)), 0)  # removed line: faint dotted
    normal = ("#9aa0a6", 1.4, "solid", 1)

    def edge_style(stage):
        style = [normal] * grid.num_edges
        if stage == 1:
            return [list(t) for t in zip(*style)]
        for k in outage:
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
    remaining.add_edges_from(tuple(e) for k, e in enumerate(grid.edges) if k not in removed)
    islands = sorted(nx.connected_components(remaining), key=len, reverse=True)
    island_colors = ["#1a73e8", "#e37400", "#188038", "#9334e6", "#d01884", "#5f6368"]
    node_island = np.zeros(grid.num_nodes, dtype=int)
    for j, comp in enumerate(islands):
        node_island[list(comp)] = j
    node_colors_final = [island_colors[min(j, len(island_colors) - 1)] for j in node_island]

    fmt = lambda ks: ", ".join(str(k + 1) for k in ks)
    in_service = grid.num_edges - len(outage)
    titles = [
        (f"① Intact grid\n{grid.num_edges} lines in service (pre-outage operating state)"),
        (f"② Initial outage: line{'s' if len(outage) > 1 else ''} {fmt(outage)} trip\n"
        f"GNN input = remaining {in_service} lines + their pre-outage features"),
        (f"③ Cascade: {' → '.join(str(k + 1) for k in cascade) or 'none'}\n"
        f"numbered in failure order (explanation mask = 1)"),
        (f"④ Final state: {len(removed)} lines out, {len(islands)} island{'s' if len(islands) > 1 else ''}\n"
        f"DNS = {grid.dns[i]:.4g} (label) · Category {CATEGORIES[grid.category[i]]}"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(17.6, 5.2))
    for stage, (ax, title) in enumerate(zip(axes, titles), start=1):
        colors, widths, styles, zorders = edge_style(stage)
        draw_grid(
            ax, grid, layout, edge_colors=colors, edge_widths=widths, edge_styles=styles, zorders=zorders,
            node_colors=node_colors_final if stage == 4 else "#5f6368",
        )
        if stage == 3:
            for step, k in enumerate(cascade, start=1):
                draw_order_badge(ax, grid, layout, k, step, order_cmap(order_norm(step)))
        ax.set_title(title, fontsize=9)
    for j, comp in enumerate(islands[:2] if len(islands) > 1 else []):
        axes[3].text(
            0.5, -0.02 - 0.05 * j, f"island {j + 1}: buses {', '.join(str(n + 1) for n in sorted(comp))}",
            transform=axes[3].transAxes, ha="center", va="top", fontsize=7, color=island_colors[j],
        )
    for a, b in pairwise(axes):  # arrows between panels
        fig.add_artist(
            FancyArrowPatch(
                (a.get_position().x1, 0.5), (b.get_position().x0, 0.5), transform=fig.transFigure,
                arrowstyle="-|>", mutation_scale=14, color="#5f6368",
            )
        )
    fig.suptitle(
        f"{GRID_TITLES[grid.name]} graph {i}: from initial outage to cascading failure "
        f"(edge numbers = blist rows; dotted = out of service)",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1), w_pad=3)
    path = out_dir / f"cascade_stages_{grid.name}_{i}.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def plot_explanations(grid, layout, out_dir, rng):
    examples = pick_examples(grid, rng)
    fig, axes = plt.subplots(1, len(examples), figsize=(4.4 * len(examples), 5.0))
    axes = np.atleast_1d(axes)
    max_len = max(max(len(grid.explanations[i]) for i in examples), 1)
    order_cmap = plt.get_cmap("plasma_r")
    order_norm = Normalize(1, max(max_len, 2))
    for ax, i in zip(axes, examples):
        colors = ["#dadce0"] * grid.num_edges
        widths = [1.0] * grid.num_edges
        styles = ["solid"] * grid.num_edges
        zorders = [1] * grid.num_edges
        outage = grid.outage_edges(i)
        cascade = grid.cascade_edges(i)
        for k in outage:
            colors[k], widths[k], styles[k], zorders[k] = "#d93025", 2.4, (0, (3, 2)), 3
        for step, k in enumerate(cascade, start=1):
            colors[k], widths[k], zorders[k] = order_cmap(order_norm(step)), 3.2, 4
        draw_grid(
            ax,
            grid,
            layout,
            edge_colors=colors,
            edge_widths=widths,
            edge_styles=styles,
            zorders=zorders,
            node_colors="#5f6368",
        )
        for step, k in enumerate(cascade, start=1):
            draw_order_badge(ax, grid, layout, k, step, order_cmap(order_norm(step)))
        cat = CATEGORIES[grid.category[i]]
        ax.set_title(
            f"graph {i} · Category {cat} ({CATEGORY_TEXT[cat]})\n"
            f"DNS = {grid.dns[i]:.4g} · initial outage: {', '.join(str(k + 1) for k in outage)}\n"
            f"cascade (in order): {', '.join(str(k + 1) for k in cascade) or '—'}",
            fontsize=8.5,
        )
    handles = [
        Line2D(
            [],
            [],
            color="#d93025",
            lw=2.4,
            ls=(0, (3, 2)),
            label="initial outage (removed from graph)",
        ),
        Line2D(
            [],
            [],
            color=order_cmap(order_norm(1)),
            lw=3.2,
            label="cascading edge, failed 1st (explanation mask = 1)",
        ),
        Line2D(
            [],
            [],
            color=order_cmap(order_norm(max_len)),
            lw=3.2,
            label=f"cascading edge, failed {ordinal(max_len)}",
        ),
        Line2D(
            [], [], color="#dadce0", lw=1.0, label="in service throughout (mask = 0)"
        ),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle(
        f"{GRID_TITLES[grid.name]}: initial outages and ground-truth explanation masks (edge numbers = blist rows)",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    path = out_dir / f"explanation_masks_{grid.name}.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path, examples


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--grids", nargs="+", default=GRIDS, choices=GRIDS)
    parser.add_argument("--data_root", default=str(PROJECT_ROOT / "dataset"))
    parser.add_argument("--out_dir", default=str(PROJECT_ROOT / "figures"))
    parser.add_argument(
        "--seed", type=int, default=0, help="seed for picking example graphs"
    )
    parser.add_argument(
        "--stages", nargs="*", default=["ieee24:21238"], metavar="GRID:INDEX",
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

    print(plot_topologies(grids, layouts, out_dir))
    print(plot_operating_states(grids, layouts, out_dir))
    for grid in grids:
        path, examples = plot_explanations(
            grid, layouts[grid.name], out_dir, np.random.default_rng(args.seed)
        )
        print(f"{path}  (graphs {examples})")
    for spec in args.stages:
        name, index = spec.split(":")
        grid = next((g for g in grids if g.name == name), None)
        if grid is not None:
            print(plot_cascade_stages(grid, layouts[name], out_dir, int(index)))


if __name__ == "__main__":
    main()
