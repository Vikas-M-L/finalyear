"""Plot the receiver operating characteristics from the fresh, labelled test set."""

from pathlib import Path
import argparse
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score
from analysis import read, arr, MODELS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--figure", type=Path, required=True)
    parser.add_argument(
        "--single", action="store_true", help="Produce the manuscript B/32 panel."
    )
    args = parser.parse_args()
    count = 1 if args.single else 3
    fig, axes = plt.subplots(
        1,
        count,
        figsize=(3.3, 2.65) if args.single else (7.1, 2.68),
        sharex=True,
        sharey=True,
    )
    axes = np.atleast_1d(axes)
    for ax, name, display in zip(
        axes, MODELS, ["CLIP B/32", "CLIP L/14", "SigLIP B/16"]
    ):
        rows = [
            r for r in read(args.out / (name + "_scores.csv")) if r["split"] == "fresh"
        ]
        for field, lab, col, ls in [
            ("score", "Raw", "#205673", "-"),
            ("center", "Centered", "#984d2f", "--"),
        ]:
            x = arr(rows, field)
            y = np.r_[np.zeros(len(x)), np.ones(len(x))]
            score = -np.r_[x[:, 0], x[:, 1]]
            fpr, tpr, _ = roc_curve(y, score)
            ax.plot(
                fpr,
                tpr,
                label=f"{lab} {roc_auc_score(y, score):.3f}",
                color=col,
                ls=ls,
                lw=1.4,
            )
        ax.plot([0, 1], [0, 1], ":", lw=0.7, c="gray")
        ax.set(
            title=display,
            xlim=(0, 1),
            ylim=(0, 1.02),
            xticks=[0, 0.5, 1],
            yticks=[0, 0.5, 1],
        )
        ax.set_aspect("equal")
        ax.legend(loc="lower right", frameon=False, fontsize=7.2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel("Edited captions flagged")
    fig.supxlabel("Supported captions flagged (false-positive rate)", fontsize=10)
    fig.tight_layout(pad=0.5)
    fig.savefig(args.figure, dpi=320)


if __name__ == "__main__":
    main()
