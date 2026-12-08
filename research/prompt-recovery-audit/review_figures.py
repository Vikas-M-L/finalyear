"""Figures for the caption verifier and review-cost analysis."""

import argparse
import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve
from pathlib import Path
from analysis import arr, read

p = argparse.ArgumentParser()
p.add_argument("--followup", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
a = p.parse_args()
r = json.loads((a.out / "review.json").read_text())
colors = ["#135d80", "#b35219", "#406c45", "#6654a0"]
styles = ["-", "--", "-.", ":"]
plt.rcParams.update(
    {"font.size": 8, "axes.spines.top": False, "axes.spines.right": False}
)


def save(fig, name):
    fig.savefig(a.out / (name + ".png"), dpi=330, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


fig, ax = plt.subplots(figsize=(3.25, 2.22), layout="constrained")
for i, (m, name) in enumerate(
    [
        ("B32", "CLIP B/32"),
        ("L14", "CLIP L/14"),
        ("SigLIP", "SigLIP"),
        ("ITM", "BLIP ITM"),
    ]
):
    rows = read(
        a.out / "BLIP_ITM.csv" if m == "ITM" else a.followup / (m + "_scores.csv")
    )
    x = arr([v for v in rows if v["split"] == "fresh"])
    f, h, _ = roc_curve(
        np.r_[np.zeros(len(x)), np.ones(len(x))], -np.r_[x[:, 0], x[:, 1]]
    )
    ax.plot(f, h, styles[i], color=colors[i], lw=1.35, label=name)
ax.plot([0, 1], [0, 1], color="grey", ls=":", lw=0.6)
ax.set(
    xlim=(0, 1),
    ylim=(0, 1.01),
    xlabel="Supported captions flagged",
    ylabel="Edited captions caught",
)
ax.legend(loc="lower right", frameon=False, fontsize=7)
save(fig, "review_roc")

fig, ax = plt.subplots(figsize=(3.25, 2.23), layout="constrained")
prevalence = np.linspace(0.001, 0.5, 400)
for i, (rule, name) in enumerate(
    [
        ("B32 tuned", "CLIP B/32"),
        ("SigLIP tuned", "SigLIP"),
        ("BLIP ITM tuned", "BLIP ITM"),
        ("SigLIP tolerance", "SigLIP conservative"),
    ]
):
    v = r["alerts"][rule]
    hits, fp = v["tp"], v["fp"]
    precision = prevalence * hits / (prevalence * hits + (1 - prevalence) * fp)
    ax.plot(
        100 * prevalence,
        100 * precision,
        styles[i],
        label=name,
        color=colors[i],
        lw=1.25,
    )
ax.set(
    xlim=(0, 50),
    ylim=(0, 100),
    xlabel="Assumed prevalence of caption edits (%)",
    ylabel="Expected alert precision (%)",
)
ax.legend(fontsize=6.7, frameon=False, loc="lower right")
ax.grid(axis="y", alpha=0.18)
save(fig, "prevalence")

fig, ax = plt.subplots(figsize=(3.25, 2.0), layout="constrained")
for i, m in enumerate(["B32", "SigLIP"]):
    z = r["controls"][m]
    ax.plot(
        [0, 1, 2],
        [r["fresh"][m]["auc"], z["bank"]["auc"], z["shuffled_mean"]],
        ["o-", "s--"][i],
        color=colors[i],
        label=["CLIP B/32", "SigLIP"][i],
        lw=1.25,
        ms=4,
    )
ax.axhline(0.5, color="grey", ls=":", lw=0.8)
ax.set(
    xticks=[0, 1, 2],
    xticklabels=["Aligned", "Bank-adjusted", "Shuffled"],
    ylabel="Single-caption ROC AUC",
    ylim=(0.35, 0.85),
)
ax.legend(loc="lower left", fontsize=7, frameon=False)
save(fig, "control_comparison")

fig, axes = plt.subplots(1, 2, figsize=(3.25, 2.0), layout="constrained", sharey=True)
limits = []
for idx, (model, ax) in enumerate(zip(["B32", "SigLIP"], axes)):
    pairs = {}
    for row in read(a.out / (model + "_photos.csv")):
        pairs.setdefault(row["pair"], {})[row["side"]] = float(
            row["pos_score"]
        ) - float(row["neg_score"])
    xy = np.array([[v["left"], v["right"]] for v in pairs.values()])
    ax.scatter(xy[:, 0], xy[:, 1], s=7, alpha=0.7, color=colors[idx])
    ax.axhline(0, color="grey", lw=0.65)
    ax.axvline(0, color="grey", lw=0.65)
    ax.set_title(["CLIP B/32", "SigLIP"][idx], fontsize=8)
    limits.append(np.abs(xy).max())
bound = 1.08 * max(limits)
for ax in axes:
    ax.set(xlim=(-bound, bound), ylim=(-bound, bound))
    ax.set_aspect("equal")
    ax.tick_params(labelsize=6)
axes[0].set_ylabel("Right-photo margin", fontsize=7.5)
fig.supxlabel("Left-photo margin (supported minus edited)", fontsize=8)
save(fig, "reciprocal")
