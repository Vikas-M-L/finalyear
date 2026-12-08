"""Compute matched comparisons, single-caption controls and alert operating costs."""

import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from scipy.stats import beta
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from analysis import MODELS, arr, auc, ci, exact, metric, read, strat, tune


def describe(y, ix):
    win = y[:, 0] > y[:, 1]
    return dict(
        paired=win.mean(),
        wins=int(win.sum()),
        p_ci=ci(win[ix].mean(1)),
        auc=auc(y),
        a_ci=ci([auc(y[k]) for k in ix]),
    )


def alert(x, t):
    result = metric(x, t)
    result["t"] = float(t)
    n = len(x)
    tp = result["tp"] / n
    fp = result["fp"] / n
    result["precision"] = {
        str(p): p * tp / (p * tp + (1 - p) * fp) if tp + fp else None
        for p in [0.01, 0.05, 0.10, 0.50]
    }
    return result


def main(a):
    data = {}
    fresh = {}
    dev = {}
    pooled = {}
    rows = {}
    for m in MODELS:
        r = read(a.followup / (m + "_scores.csv"))
        d = [x for x in r if x["split"] == "dev"]
        f = [x for x in r if x["split"] == "fresh"]
        p = [x for x in read(a.pilot / m / "sugar.csv") if x["split"] == "test"]
        assert len({x["filename"] for x in d + p + f}) == 600
        dev[m] = arr(d)
        fresh[m] = arr(f)
        pooled[m] = arr(p + f)
        rows[m] = r
        if m == MODELS[0]:
            keys = [(x["filename"], x["pos"], x["neg"]) for x in p + f]
            dev_keys = [(x["filename"], x["pos"], x["neg"]) for x in d]
        else:
            assert keys == [(x["filename"], x["pos"], x["neg"]) for x in p + f]
            assert dev_keys == [(x["filename"], x["pos"], x["neg"]) for x in d]
    rng = np.random.default_rng(629)
    ix = strat(f, 2500, rng)
    di = strat(d, 2500, rng)
    # Preserve cohort and edit mix when combining the historical and fresh results.
    ip = np.column_stack((strat(p, 2500, rng), len(p) + strat(f, 2500, rng)))
    data["pooled"] = {m: describe(y, ip) for m, y in pooled.items()}
    data["comparisons"] = {
        m: exact(pooled["B32"][:, 0] > pooled["B32"][:, 1], y[:, 0] > y[:, 1])
        for m, y in pooled.items()
        if m != "B32"
    }
    data["fresh"] = {m: describe(y, ix) for m, y in fresh.items()}
    data["category"] = {
        m: {
            c: float((y[:, 0] > y[:, 1])[[r["cat"] == c for r in f]].mean())
            for c in sorted({r["cat"] for r in f})
        }
        for m, y in fresh.items()
    }
    dstack = np.stack([dev[m] for m in MODELS])
    fstack = np.stack([fresh[m] for m in MODELS])

    def blend(training, scored):
        return (
            (scored - training.mean((1, 2), keepdims=True))
            / training.std((1, 2), keepdims=True)
        ).mean(0)

    dev["blend"] = blend(dstack, dstack)
    fresh["blend"] = blend(dstack, fstack)
    data["alerts"] = {"B32 fixed": alert(fresh["B32"], 0.2)}
    data["budget"] = {}
    n = len(d)
    rank = max(k for k in range(1, n + 1) if beta.ppf(0.95, k, n + 1 - k) <= 0.1)
    for m in [*MODELS, "blend"]:
        data["alerts"][m + " tuned"] = alert(fresh[m], tune(dev[m]))
        t = np.sort(dev[m][:, 0])[12]
        vals = []
        for k in di:
            reference = (
                blend(dstack[:, k, :], dstack[:, k, :]) if m == "blend" else dev[m][k]
            )
            vals.append(np.sort(reference[:, 0])[12])
        data["alerts"][m + " budget"] = alert(fresh[m], t)
        data["budget"][m] = dict(t_ci=ci(vals), dev_fp=metric(dev[m], t)["fp"])
    safe = np.sort(dev["SigLIP"][:, 0])[rank - 1]
    data["alerts"]["SigLIP tolerance"] = alert(fresh["SigLIP"], safe)
    data["tolerance"] = {
        "rank": rank,
        "upper": beta.ppf(0.95, rank, n + 1 - rank),
        "dev_fp": metric(dev["SigLIP"], safe)["fp"],
    }
    native = json.loads((a.out / "siglip_native.json").read_text())
    data["native"] = native
    data["alerts"]["SigLIP native"] = alert(fresh["SigLIP"], native["cosine_cutoff"])

    # Low-dimensional caption-style control and a stronger character-language baseline.
    def flatten(items):
        return [
            " ".join(row[key].lower().split())
            for row in items
            for key in ("pos", "neg")
        ]

    tr, te = flatten(d), flatten(f)
    Y = np.tile([1, 0], len(d))
    text_features = TfidfVectorizer(
        analyzer="char", ngram_range=(2, 5), min_df=2, sublinear_tf=True
    )
    train = text_features.fit_transform(tr)
    test = text_features.transform(te)
    clf = LogisticRegression(C=1, solver="liblinear", random_state=629).fit(train, Y)
    styles = clf.decision_function(test).reshape(-1, 2)
    sign = (
        1 if auc(np.array([len(t.split()) for t in tr]).reshape(-1, 2)) >= 0.5 else -1
    )
    data["text"] = {
        "char": describe(styles, ix),
        "length": describe(
            sign * np.array([len(t.split()) for t in te]).reshape(-1, 2), ix
        ),
        "length_sign": sign,
    }
    data["controls"] = {}
    data["photos"] = {}
    for m in ("B32", "SigLIP"):
        store = np.load(a.out / (m + "_controls.npz"))
        r = rows[m]
        assert list(store["filename"]) == [x["filename"] for x in r]
        mask = np.array([x["split"] == "fresh" for x in r])
        v, pos, neg = [store[k][mask] for k in ("image", "positive", "negative")]
        offset = store["offset"][mask]
        y = fresh[m]
        adjusted = y - offset[:, None]
        assert np.array_equal(y[:, 0] > y[:, 1], adjusted[:, 0] > adjusted[:, 1])
        rng = np.random.default_rng(730)
        groups = [
            rng.permutation([i for i, row in enumerate(f) if row["cat"] == c])
            for c in sorted({r["cat"] for r in f})
        ]
        sh = []
        ids = np.arange(len(y))
        all_scores = [v @ pos.T, v @ neg.T]
        for k in range(1, 120):
            j = ids.copy()
            for group in groups:
                j[group] = np.roll(group, k)
            assert np.all(ids != j)
            sh.append(auc(np.column_stack([s[j, ids] for s in all_scores])))
        data["controls"][m] = {
            "bank": describe(adjusted, ix),
            "delta_ci": ci([auc(adjusted[k]) - auc(y[k]) for k in ix]),
            "shuffled_mean": float(np.mean(sh)),
            "shuffled_range": [min(sh), max(sh)],
        }
        photos = read(a.out / (m + "_photos.csv"))
        assert len(photos) == 96
        pairs = {}
        for r in photos:
            pairs.setdefault(r["pair"], {})[r["side"]] = float(r["pos_score"]) > float(
                r["neg_score"]
            )
        assert len(pairs) == 48 and all(
            set(pair) == {"left", "right"} for pair in pairs.values()
        )
        data["photos"][m] = {
            "left": sum(v["left"] for v in pairs.values()),
            "right": sum(v["right"] for v in pairs.values()),
            "both": sum(all(v.values()) for v in pairs.values()),
        }
    itm = read(a.out / "BLIP_ITM.csv")
    assert [x["filename"] for x in itm] == [x["filename"] for x in rows["B32"]]
    D = arr([x for x in itm if x["split"] == "dev"])
    T = arr([x for x in itm if x["split"] == "fresh"])
    data["itm"] = describe(T, ix)
    data["itm"]["delta_vs_siglip_ci"] = ci(
        [auc(T[k]) - auc(fresh["SigLIP"][k]) for k in ix]
    )
    data["alerts"]["BLIP ITM tuned"] = alert(T, tune(D))
    data["family"] = {}
    for m in MODELS:
        g = read(a.pilot / m / "generated.csv")
        sizes = Counter(r["family"] for r in g)
        summary = {}
        for label, items in [
            ("one_prompt", [r for r in g if sizes[r["family"]] == 1]),
            ("multi_prompt", [r for r in g if sizes[r["family"]] > 1]),
        ]:
            summary[label] = {
                "n": len(items),
                "mean_overlap": np.mean([float(r["overlap"]) for r in items]),
                "mean_gap": np.mean(
                    [
                        float(r["uniform"]) - (float(r["pos"]) > float(r["neg"]))
                        for r in items
                    ]
                ),
            }
        data["family"][m] = summary
    (a.out / "review.json").write_text(
        json.dumps(data, indent=2, default=lambda v: v.item()), encoding="utf8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for n in ["followup", "pilot", "out"]:
        parser.add_argument("--" + n, type=Path, required=True)
    main(parser.parse_args())
