"""Plot external AUC with confidence intervals that keep both views of a pair together."""

import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    a = parser.parse_args()
    results = json.loads((a.out / "operating.json").read_text())["external"]
    fig, ax = plt.subplots(figsize=(3.3, 2.25), layout="constrained")
    names = ["horizontal", "horizontal_alt", "vertical", "identity"]
    for n, (model, lab, color, marker) in enumerate(
        [
            ("B32", "CLIP B/32", "#296489", "o"),
            ("SigLIP", "SigLIP", "#a44e1f", "s"),
            ("ITM", "BLIP ITM", "#476f46", "^"),
        ]
    ):
        vals = np.array([results[model][k]["auc"] for k in names])
        bounds = np.array([results[model][k]["auc_ci"] for k in names]).T
        ax.errorbar(
            np.arange(4) + (n - 1) * 0.19,
            vals,
            yerr=np.maximum(0, np.vstack([vals - bounds[0], bounds[1] - vals])),
            label=lab,
            fmt=marker,
            ms=3,
            color=color,
            lw=0.9,
            capsize=2,
        )
    ax.axhline(0.5, color="gray", ls=":", lw=0.8)
    ax.set(
        xlim=(-0.45, 3.45),
        ylim=(0, 1.05),
        xticks=range(4),
        xticklabels=["Left/right", "Rephrased", "On/under", "Object"],
        ylabel="Single-caption ROC AUC",
    )
    ax.legend(loc="lower left", ncol=3, frameon=False, fontsize=6.7)
    ax.tick_params(labelsize=7)
    ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(a.out / "external.png", dpi=330)
    plt.close(fig)
