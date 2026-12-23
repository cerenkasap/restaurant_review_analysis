"""Draw reports/accuracy.png from reports/metrics.json.

Run with ``python -m restaurant_sentiment.plot``.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .data import ROOT

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
WITHOUT, WITH = "#257de0", "#f47230"


def main() -> None:
    metrics = json.loads((ROOT / "reports" / "metrics.json").read_text())
    recipes = {k: v for k, v in metrics["recipes"].items() if k != "Always one class"}
    guess = metrics["majority_accuracy_with_negation"] * 100

    fig, ax = plt.subplots(figsize=(9, 4.4), dpi=160)
    rows = range(len(recipes))
    for row, result in zip(rows, recipes.values(), strict=True):
        left = result["accuracy_with_negation"] * 100
        right = result["accuracy_without_negation"] * 100
        ax.plot([left, right], [row, row], color="#c4c4c4", linewidth=2, zorder=1)
        for value, color, side in [(left, WITH, -1), (right, WITHOUT, 1)]:
            ax.scatter(value, row, s=90, color=color, edgecolor="white", linewidth=1.5, zorder=3)
            ax.annotate(
                f"{value:.0f}%",
                (value, row),
                (side * 9, 0),
                textcoords="offset points",
                ha="left" if side > 0 else "right",
                va="center",
                color=INK,
                fontsize=10,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
            )
    ax.axvline(guess, color=MUTED, linewidth=1, linestyle=(0, (4, 3)), zorder=0)
    ax.annotate(
        'Always guessing "negative"\non reviews with a negation',
        (guess, -0.75),
        (-6, 0),
        textcoords="offset points",
        ha="right",
        va="center",
        color=MUTED,
        fontsize=9,
    )
    ax.scatter([], [], s=90, color=WITH, label="Reviews with a negation")
    ax.scatter([], [], s=90, color=WITHOUT, label="Other reviews")
    ax.legend(
        loc="lower left", bbox_to_anchor=(0, 1), ncols=2, frameon=False, labelcolor=INK, fontsize=10
    )
    ax.set_yticks(rows, recipes, color=INK, fontsize=10.5)
    ax.set_ylim(len(recipes) - 0.5, -1.15)
    ax.set_xlim(60, 100)
    ax.set_xticks(range(60, 101, 10), [f"{x}%" for x in range(60, 101, 10)], color=MUTED)
    ax.set_xlabel("Accuracy in cross-validation", color=MUTED)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    fig.tight_layout()
    fig.savefig(ROOT / "reports" / "accuracy.png")


if __name__ == "__main__":
    main()
