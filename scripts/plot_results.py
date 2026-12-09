"""Rebuild the three blog figures from the committed result tables."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / "results"
OUT = RESULTS / "figures"
GRIDS = ("ieee24", "ieee39", "uk")
SEEDS = (0, 100, 300, 700, 1000)
MODELS = ("GCN", "GAT", "GIN", "TransformerConv", "PNA", "GPS",
          "PNA–GPS", "PNA–GPS with peak flow")
TEAL, BLUE, GRAY = "#00786d", "#27598c", "#646f7e"


def color(model):
    if model.startswith("PNA–GPS"):
        return TEAL
    if model in ("GPS", "PNA"):
        return BLUE
    return GRAY


def table_rows(path):
    for line in path.read_text().splitlines():
        if line.startswith("|"):
            yield [cell.strip() for cell in line.strip("|").split("|")]


def paired_scores(grid):
    rows = {(int(s), m): (float(mse), float(r2))
            for row in table_rows(RESULTS / f"{grid}_matched_regression.md")
            if len(row) == 4 and row[0].isdigit() for s, m, mse, r2 in [row]}
    return np.array([[rows[s, m] for s in SEEDS] for m in MODELS])


def panels(titles, models, heading, subtitle, width):
    fig, axes = plt.subplots(1, len(titles), figsize=(width, 5.8), sharey=True, squeeze=False)
    fig.subplots_adjust(left=2.35/width, right=.97, bottom=.15, top=.77, wspace=.17)
    fig.text(.035, .94, heading, fontsize=16, weight="bold", color="#192e42")
    fig.text(.035, .875, subtitle, fontsize=10, color="#47576a")
    for ax, title in zip(axes.flat, titles):
        ax.set_title(title, loc="left", fontsize=12, weight="bold")
        ax.set_ylim(len(models)-.5, -.5)
        ax.set_yticks(range(len(models)), labels=models)
        ax.grid(axis="x", color="#e1e6eb")
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6, labelsize=9)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#aab5be")
    return fig, axes.ravel()


def paired_points(ax, values):
    offsets = np.linspace(-.17, .17, len(SEEDS))
    for y, (model, scores) in enumerate(zip(MODELS, values)):
        ax.scatter(scores, y+offsets, s=18, color=color(model), alpha=.4, linewidths=0)
        ax.scatter(scores.mean(), y, s=48, marker="D", color=color(model), edgecolors="white", linewidths=.7)


def save(fig, name):
    fig.savefig(OUT / name, dpi=180, facecolor="white")
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    data = {g: paired_scores(g) for g in GRIDS}
    fig, axes = panels([g.upper() for g in GRIDS], MODELS, "Within-grid regression across five matched splits",
                       "MSE reduction versus TransformerConv on the same split (%)   ·   positive is better   ·   dot = seed, diamond = mean", 13)
    for ax, grid in zip(axes, GRIDS):
        mse = data[grid][:, :, 0]
        relative = 100 * (1 - mse / mse[MODELS.index("TransformerConv")])
        paired_points(ax, relative)
        ax.axvline(0, color="#85929c", lw=.9, zorder=0)
        ax.set_xlabel("Paired MSE reduction (%)")
    lo = min(ax.get_xlim()[0] for ax in axes)
    hi = max(ax.get_xlim()[1] for ax in axes)
    for ax in axes:
        ax.set_xlim(lo, hi)
    save(fig, "within_grid_mse.png")

    fig, (ax,) = panels(["IEEE24"], MODELS, "Peak flow improves the hybrid’s IEEE24 severity predictions",
                        "Test R² averaged over batches of eight   ·   higher is better   ·   dot = seed, diamond = mean", 9)
    paired_points(ax, data["ieee24"][:, :, 1])
    ax.axvline(0, color="#85929c", lw=.9, zorder=0)
    ax.set_xlabel("Batchwise test R²")
    save(fig, "ieee24_r2.png")

    models = (*MODELS, "Constant source-training mean", "Always zero")
    scores = {row[0]: (float(row[1]), float(row[4])) for row in
              table_rows(RESULTS / "ieee118_cross_grid_hybrid.md") if row[0] in models}
    fig, axes = panels(["All 122,500 scenarios", "6,235 positive-DNS scenarios"], models,
                       "Transfer to unseen IEEE118", "Trained on IEEE24, IEEE39 and UK   ·   seed 0   ·   lower is better on both log scales", 11.5)
    for col, (ax, label) in enumerate(zip(axes, ["Test MSE", "Positive-case MAE"])):
        for y, model in enumerate(models):
            ax.scatter(scores[model][col], y, s=45, color=color(model), marker="o" if model in MODELS else "x")
        ax.set_xscale("log")
        ax.set_xlabel(label + " (log scale)")
    save(fig, "ieee118_transfer.png")


if __name__ == "__main__":
    main()
