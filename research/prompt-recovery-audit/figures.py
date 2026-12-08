import argparse
import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from analysis import read, arr
from sklearn.metrics import roc_curve

parser = argparse.ArgumentParser(description="Generate the figures in the paper.")
parser.add_argument(
    "--out",
    type=Path,
    required=True,
    help="Folder containing analysis.json and score tables",
)
root = parser.parse_args().out
data = json.loads((root / "analysis.json").read_text())
models = data["models"]
names = ["CLIP B/32", "CLIP L/14", "SigLIP B/16"]
colors = ["#07567a", "#b5551d", "#406947"]
plt.rcParams.update(
    {"font.size": 8, "axes.spines.top": False, "axes.spines.right": False}
)


def save(fig, name):
    fig.savefig(root / (name + ".png"), dpi=330, bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)


fig, ax = plt.subplots(figsize=(3.25, 2.35), layout="constrained")
for (m, s), name, color, ls in zip(models.items(), names, colors, ["-", "--", "-."]):
    x = arr([r for r in read(root / (m + "_scores.csv")) if r["split"] == "fresh"])
    f, h, _ = roc_curve(
        np.r_[np.zeros(len(x)), np.ones(len(x))], -np.r_[x[:, 0], x[:, 1]]
    )
    ax.plot(
        f,
        h,
        ls,
        color=color,
        lw=1.25,
        label=f"{name}  {s['scores']['score']['auc']:.3f}",
    )
ax.plot([0, 1], [0, 1], ":", color="grey", lw=0.7)
ax.set(
    xlabel="Fraction of supported captions flagged",
    ylabel="Fraction of edits caught",
    xlim=(0, 1),
    ylim=(0, 1.02),
)
ax.legend(fontsize=7, loc="lower right", frameon=False)
save(fig, "roc_all")

fig, ax = plt.subplots(figsize=(3.25, 2.05), layout="constrained")
for i, ((m, s), name, color) in enumerate(zip(models.items(), names, colors)):
    vals = [
        s["fresh_by_category"][k] * 100
        for k in ["replace_obj", "replace_att", "replace_rel"]
    ]
    ax.plot(
        [0, 1, 2],
        vals,
        ["o-", "s--", "^-."][i],
        label=name,
        color=color,
        markersize=4,
        lw=1.2,
    )
ax.set(
    xticks=[0, 1, 2],
    xticklabels=["Object", "Attribute", "Relation"],
    ylabel="Pairs ranked correctly (%)",
    ylim=(45, 100),
    xlim=(-0.12, 2.12),
)
ax.legend(loc="lower left", frameon=False, fontsize=7)
ax.grid(axis="y", alpha=0.18)
save(fig, "by_edit")

fig, ax = plt.subplots(figsize=(3.25, 2.0), layout="constrained")
rules = [
    models["B32"]["fixed"],
    models["B32"]["transfer"]["test_dev"],
    data["fusion"]["balanced"],
    data["fusion"]["budget"],
]
loc = np.arange(4)
for i, (key, name, color) in enumerate(
    [
        ("tp", "Edited captions caught", colors[0]),
        ("fp", "Supported captions flagged", colors[1]),
    ]
):
    ax.barh(
        loc + (i - 0.5) * 0.36, [r[key] for r in rules], 0.34, color=color, label=name
    )
ax.set(
    yticks=loc,
    yticklabels=["B/32 fixed", "B/32 tuned", "Blend tuned", "Blend budget"],
    xlabel="Caption count (360 per class)",
    xlim=(0, 360),
)
ax.invert_yaxis()
ax.legend(loc="upper right", fontsize=6.4, frameon=False)
save(fig, "queue")

fig, ax = plt.subplots(figsize=(3.25, 2.05), layout="constrained")
for i, ((_, result), name, color) in enumerate(zip(models.items(), names, colors)):
    curve = sorted((float(k), v[1] * 100) for k, v in result["family"].items())
    x, y = zip(*curve)
    ax.plot(
        x, y, ["o-", "s--", "^-."][i], label=name, color=color, lw=1.2, markersize=4
    )
ax.set(
    xlabel="Minimum text similarity for family membership",
    ylabel="Family-weighted gap (pp)",
    xticks=[0.35, 0.50, 0.65, 0.80],
)
ax.grid(axis="y", alpha=0.18)
ax.legend(loc="best", frameon=False, fontsize=7)
save(fig, "family")
