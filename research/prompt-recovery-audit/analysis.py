"""Reconstruct all endpoints from the released score tables, without loading model weights."""

from pathlib import Path
import argparse, json, csv
import numpy as np
from scipy.stats import binomtest, spearmanr
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score

MODELS = ["B32", "L14", "SigLIP"]


def read(p):
    with open(p, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def arr(rows, suffix="score"):
    return np.array(
        [[float(r["pos_" + suffix]), float(r["neg_" + suffix])] for r in rows]
    )


def auc(x):
    # Count the supported captions below each edit, with half credit for tied scores.
    p = np.sort(x[:, 0])
    n = x[:, 1]
    return 1 - np.mean(
        (np.searchsorted(p, n, "left") + np.searchsorted(p, n, "right")) / (2 * len(p))
    )


def metric(x, t):
    fp = np.sum(x[:, 0] < t)
    tp = np.sum(x[:, 1] < t)
    return {
        "fp": int(fp),
        "tp": int(tp),
        "ba": float((tp + len(x) - fp) / (2 * len(x))),
    }


def tune(x):
    u = np.unique(x)
    c = np.r_[u[0] - 1, (u[:-1] + u[1:]) / 2, u[-1] + 1]
    p = np.sort(x[:, 0])
    n = np.sort(x[:, 1])
    objective = np.searchsorted(n, c, "left") - np.searchsorted(p, c, "left")
    return float(c[objective.argmax()])


def ci(a):
    return np.quantile(a, [0.025, 0.975]).tolist()


def exact(w1, w2):
    a = int(np.sum(w1 & ~w2))
    b = int(np.sum(~w1 & w2))
    return [a, b, float(binomtest(a, a + b, 0.5).pvalue) if a + b else 1.0]


def mcn(rows1, rows2):
    assert [x["filename"] for x in rows1] == [x["filename"] for x in rows2]
    x, y = arr(rows1), arr(rows2)
    return exact(x[:, 0] > x[:, 1], y[:, 0] > y[:, 1])


def strat(rows, n, rng):
    cats = np.array([r["cat"] for r in rows])
    return np.column_stack(
        [
            rng.choice(np.where(cats == k)[0], (n, (cats == k).sum()))
            for k in sorted(set(cats))
        ]
    )


def analyze(previous, folder, manifest):
    src = read(manifest)
    result = {}
    old = {}
    fresh = {}
    nr = 2500
    oldg = [read(previous / m / "generated.csv") for m in MODELS]
    ids = [int(r["row"]) for r in oldg[0]]
    prompts = [src[i]["prompt"] for i in ids]
    tf = TfidfVectorizer(ngram_range=(1, 2)).fit_transform(prompts)
    sim = (tf @ tf.T).toarray()
    for j, m in enumerate(MODELS):
        rows = read(folder / (m + "_scores.csv"))
        old[m] = [r for r in read(previous / m / "sugar.csv") if r["split"] == "test"]
        te = [r for r in rows if r["split"] == "fresh"]
        dv = [r for r in rows if r["split"] == "dev"]
        fresh[m] = te
        assert (
            len(te) == 360
            and len(dv) == 120
            and len(set(r["filename"] for r in rows + old[m])) == 600
        )
        formats = {}
        rng = np.random.default_rng(316)
        ix = strat(te, nr, rng)
        idv = strat(dv, nr, rng)
        x = arr(te)
        xx = arr(dv)
        gen = oldg[j]
        g = np.array([[float(r["pos"]), float(r["neg"])] for r in gen])
        assert [int(r["row"]) for r in gen] == ids
        wins = g[:, 0] > g[:, 1]
        gap = np.array([float(r["uniform"]) for r in gen]) - wins
        fam = {}
        for cut in [0.35, 0.50, 0.65, 0.8]:
            nf, k = connected_components(sim >= cut, directed=False)
            counts = np.bincount(k)
            weights = (1 / counts[k]) / nf
            if cut == 0.5:
                assert np.array_equal(k, np.array([int(r["family"]) for r in gen]))
                null = np.array([weights @ rng.permutation(gap) for _ in range(nr)])
                audit = {
                    "equal_prompt": gap.mean(),
                    "equal_family": weights @ gap,
                    "shuffle_interval": ci(null),
                    "shuffle_mean": null.mean(),
                    "max_size": int(counts.max()),
                    "singleton_components": int(np.sum(counts == 1)),
                }
            fam[str(cut)] = [int(nf), weights @ gap]
        for suf in ["score", "center"]:
            Y = arr(te, suf)
            X = arr(dv, suf)
            t = tune(X)
            w = Y[:, 0] > Y[:, 1]
            au = auc(Y)
            assert (
                abs(
                    au
                    - roc_auc_score(
                        np.r_[np.ones(len(Y)), np.zeros(len(Y))],
                        np.r_[Y[:, 0], Y[:, 1]],
                    )
                )
                < 1e-10
            )
            ba = metric(Y, t)
            ba["ci"] = ci(
                np.mean(((Y[:, 1] < t).astype(float) + (Y[:, 0] >= t))[ix], axis=1) / 2
            )
            rate = w.mean()
            boot = np.array([auc(Y[k]) for k in ix])
            formats[suf] = dict(
                auc=au,
                auc_ci=ci(boot),
                paired=rate,
                paired_ci=ci(w[ix].mean(1)),
                t=t,
                test=ba,
                n=len(te),
                gap=rate - au,
                gap_ci=ci(w[ix].mean(1) - boot),
            )
            if suf == "score":
                rawboot = boot
            else:
                formats[suf]["delta_ci"] = ci(boot - rawboot)
        tuned = formats["score"]["t"]
        source = tune(g)
        sourceboot = np.array(
            [tune(g[k]) for k in rng.integers(len(g), size=(nr, len(g)))]
        )
        devboot = np.array([tune(xx[k]) for k in idv])
        transfer = dict(
            t_source=source,
            t_dev=tuned,
            difference=tuned - source,
            source_ci=ci(sourceboot),
            dev_ci=ci(devboot),
            difference_ci=ci(devboot - sourceboot),
            test_source=metric(x, source),
            test_dev=metric(x, tuned),
            changed_positive=int(
                np.count_nonzero((x[:, 0] < source) != (x[:, 0] < tuned))
            ),
            changed_negative=int(
                np.count_nonzero((x[:, 1] < source) != (x[:, 1] < tuned))
            ),
        )
        ctrl = read(folder / (m + "_spatial.csv"))
        sp = {}
        for layout in ["original", "varied"]:
            sp[layout] = {}
            for ti in "012":
                vv = arr(
                    [r for r in ctrl if r["layout"] == layout and r["template"] == ti]
                )
                w = vv[:, 0] > vv[:, 1]
                sp[layout][ti] = [
                    int(w.sum()),
                    len(w),
                    int(w.reshape(-1, 2).all(1).sum()),
                    len(w) // 2,
                ]
        spatial_old = [
            r for r in read(previous / m / "controlled.csv") if r["cat"] == "relation"
        ]
        oldv = arr(spatial_old)
        newv = arr(
            [r for r in ctrl if r["layout"] == "original" and r["template"] == "0"]
        )
        assert np.array_equal(oldv[:, 0] > oldv[:, 1], newv[:, 0] > newv[:, 1])
        result[m] = dict(
            scores=formats,
            transfer=transfer,
            fixed=metric(x, 0.2),
            family=fam,
            family_audit=audit,
            spatial=sp,
            raw_pos_neg_corr=float(spearmanr(x[:, 0], x[:, 1]).statistic),
            fresh_by_category={
                k: float(
                    np.mean(
                        [
                            float(r["pos_score"]) > float(r["neg_score"])
                            for r in te
                            if r["cat"] == k
                        ]
                    )
                )
                for k in sorted(set(r["cat"] for r in te))
            },
        )
    mcs = {
        tag: {m: mcn(which["B32"], which[m]) for m in MODELS[1:]}
        for tag, which in [("original", old), ("fresh", fresh)]
    }
    # Exploratory equal-weight alert. Use only development scores to align cosine scales.
    blend_dev = []
    blend_test = []
    for m in MODELS:
        rows = read(folder / (m + "_scores.csv"))
        dv = [r for r in rows if r["split"] == "dev"]
        tt = [r for r in rows if r["split"] == "fresh"]
        assert [x["filename"] for x in tt] == [x["filename"] for x in fresh["B32"]]
        X = arr(dv)
        Y = arr(tt)
        mean = X.mean()
        sd = X.std()
        blend_dev.append((X - mean) / sd)
        blend_test.append((Y - mean) / sd)
    D = np.mean(blend_dev, axis=0)
    T = np.mean(blend_test, axis=0)
    t_bal = tune(D)
    # Strictly below the thirteenth supported development score permits at most 12/120 false flags.
    t_budget = np.sort(D[:, 0])[int(0.10 * len(D))]
    samples = strat(fresh["B32"], nr, np.random.default_rng(316))
    boot = np.array([auc(T[i]) for i in samples])
    fusion = dict(
        auc=auc(T),
        auc_ci=ci(boot),
        t_bal=t_bal,
        t_budget=t_budget,
        balanced=metric(T, t_bal),
        budget=metric(T, t_budget),
        budget_dev=metric(D, t_budget),
        delta_auc_ci={
            m: ci(boot - np.array([auc(arr0[ix]) for ix in samples]))
            for m, arr0 in [(m, arr(fresh[m])) for m in MODELS]
        },
    )
    out = {"models": result, "paired_tests": mcs, "fusion": fusion}
    (folder / "analysis.json").write_text(
        json.dumps(out, indent=2, default=lambda v: v.item())
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--previous", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    a = p.parse_args()
    analyze(a.previous, a.out, a.manifest)
