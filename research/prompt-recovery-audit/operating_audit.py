"""ROC envelopes, uncertainty, fine-tuning membership and reciprocal-photo diagnostics."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
import numpy as np
from analysis import read, arr, auc, metric, tune, strat, ci

MODELS = ["B32", "SigLIP", "ITM"]


def write(path, rows):
    with path.open("w", newline="", encoding="utf8") as dest:
        writer = csv.DictWriter(dest, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def manifest_rows(path):
    """Read the top-level array incrementally so a CPU scoring job can run alongside it."""
    decoder = json.JSONDecoder()
    with path.open(encoding="utf8") as source:
        assert source.read(1) == "["
        data = ""
        while True:
            part = source.read(1048576)
            data += part
            idx = 0
            while idx < len(data):
                if data[idx].isspace() or data[idx] == ",":
                    idx += 1
                    continue
                if data[idx] == "]":
                    return
                try:
                    record, end = decoder.raw_decode(data, idx)
                except json.JSONDecodeError:
                    if not part:
                        raise
                    break
                yield record
                idx = end
            data = data[idx:]
            if not part:
                raise ValueError("Truncated training manifest")


def audit_manifest(path, rows, out):
    targets = {int(Path(r["filename"]).stem): set() for r in rows}

    def normalized(text):
        return " ".join(re.findall(r"\w+", text.casefold()))

    ids = set()
    count = 0
    for ann in manifest_rows(path):
        count += 1
        image_id = int(re.search(r"(\d+)\.jpg$", ann["image"]).group(1))
        ids.add(image_id)
        if image_id in targets:
            targets[image_id].add(normalized(ann["caption"]))
    member = []
    for row in rows:
        key = int(Path(row["filename"]).stem)
        member.append(
            dict(
                filename=row["filename"],
                split=row["split"],
                in_retrieval_train=key in ids,
                supported_caption_in_train=normalized(row["pos"]) in targets[key],
            )
        )
    write(out / "membership.csv", member)
    digest = sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1048576), b""):
            digest.update(block)
    (out / "manifest.json").write_text(
        json.dumps(dict(sha256=digest.hexdigest(), images=len(ids), annotations=count))
    )


def precision(tp, fp, p):
    return p * tp / (p * tp + (1 - p) * fp)


def analyze(a):
    allrows = {
        m: read(
            a.review / "BLIP_ITM.csv"
            if m == "ITM"
            else a.followup / (m + "_scores.csv")
        )
        for m in MODELS
    }
    rows = allrows["ITM"]
    if a.manifest:
        audit_manifest(a.manifest, allrows["B32"], a.out)
    membership = read(a.out / "membership.csv")
    assert [r["filename"] for r in rows] == [r["filename"] for r in membership]
    fresh = [r for r in rows if r["split"] == "fresh"]
    dev = [r for r in rows if r["split"] == "dev"]
    rng = np.random.default_rng(7129)
    ix = strat(fresh, 5000, rng)
    dx = strat(dev, 5000, rng)
    summary = {"models": {}, "membership": {}, "external": {}}
    for split in ["fresh", "dev"]:
        w = [r for r in membership if r["split"] == split]
        summary["membership"][split] = [
            sum(r["in_retrieval_train"] == "True" for r in w),
            len(w),
        ]
        summary["membership"][split + "_caption"] = sum(
            r["supported_caption_in_train"] == "True" for r in w
        )
    curves = []
    nat = json.loads((a.review / "siglip_native.json").read_text())["cosine_cutoff"]
    for m, rr in allrows.items():
        assert [r["filename"] for r in rr] == [r["filename"] for r in rows]
        x = arr([r for r in rr if r["split"] == "fresh"])
        d = arr([r for r in rr if r["split"] == "dev"])
        t = tune(d)
        ts = np.array([tune(d[k]) for k in dx])
        fd = metric(x, t)
        z = {
            "cutoff": t,
            "dev": metric(d, t),
            "test": fd,
            "precision": {},
            "matched": {},
            "budget": {},
            "auc": auc(x),
        }
        tp = (x[:, 1] < t)[ix].sum(1)
        fp = (x[:, 0] < t)[ix].sum(1)
        xp = x[ix]
        tp2 = (xp[:, :, 1] < ts[:, None]).sum(1)
        fp2 = (xp[:, :, 0] < ts[:, None]).sum(1)
        for p in [0.01, 0.05]:
            z["precision"][str(p)] = {
                "estimate": precision(fd["tp"], fd["fp"], p),
                "fixed_ci": ci(precision(tp, fp, p)),
                "refit_ci": ci(precision(tp2, fp2, p)),
            }
        cutoff = np.sort(d[:, 0])[12]
        z["budget"] = {**metric(x, cutoff), "cutoff": cutoff}
        thresholds = np.r_[np.unique(x), np.nextafter(x.max(), np.inf)]
        for u in thresholds:
            curves.append({"model": m, "cutoff": u, **metric(x, u)})
        for k in [24, 53, 114]:
            u = np.sort(x[:, 0])[k]
            op = metric(x, u)
            assert op["fp"] == k
            z["matched"][str(k)] = {"cutoff": u, **op}
        if m == "SigLIP":
            z["native"] = metric(x, nat)
            ba_native = ((xp[:, :, 1] < nat).sum(1) + (xp[:, :, 0] >= nat).sum(1)) / 720
            z["native_delta_fixed_ci"] = ci(ba_native - (tp + 360 - fp) / 720)
            z["native_delta_refit_ci"] = ci(ba_native - (tp2 + 360 - fp2) / 720)
        mask = np.array(
            [
                r["in_retrieval_train"] == "True"
                for r in membership
                if r["split"] == "fresh"
            ]
        )
        z["auc_by_overlap"] = {
            k: auc(x[i]) if np.any(i) else None
            for k, i in [("in", mask), ("out", ~mask)]
        }
        z["auc_by_overlap_ci"] = {}
        for label, keep in [("in", mask), ("out", ~mask)]:
            if np.any(keep):
                split_rows = [r for r, retain in zip(fresh, keep) if retain]
                subset = x[keep]
                samples = strat(split_rows, 2500, np.random.default_rng(1503))
                z["auc_by_overlap_ci"][label] = ci([auc(subset[k]) for k in samples])
        summary["models"][m] = z
    write(a.out / "roc_points.csv", curves)
    if a.internal_only:
        (a.out / "internal.json").write_text(
            json.dumps(summary, indent=2, default=lambda x: x.item())
        )
        return
    for m in MODELS:
        records = read(a.out / (m + "_external.csv"))
        summary["external"][m] = {}
        for task in ["horizontal", "horizontal_alt", "vertical", "identity"]:
            rr = [r for r in records if r["task"] == task]
            paired = {}
            for r in rr:
                paired.setdefault(r["pair"], []).append(r)
            ordered = []
            for items in paired.values():
                assert len(items) == 2
                v, w = sorted(
                    items, key=lambda r: r["view"] not in ["left", "on", "first"]
                )
                assert v["pos"] == w["neg"] and w["pos"] == v["neg"]
                ordered.extend([v, w])
            x = arr(ordered)
            marg = (x[:, 0] - x[:, 1]).reshape(-1, 2)
            n = len(marg)
            boot = np.random.default_rng(1982).integers(n, size=(2500, n))
            indices = (2 * boot[:, :, None] + np.arange(2)).reshape(2500, -1)
            preference = (marg[:, 0] - marg[:, 1]) / 2
            response = marg.mean(1)
            correct = (marg > 0).all(1)
            summary["external"][m][task] = {
                "n": n,
                "wins": int((marg > 0).sum()),
                "both": int(correct.sum()),
                "auc": auc(x),
                "auc_ci": ci([auc(x[k]) for k in indices]),
                "median_abs_preference": np.median(abs(preference)),
                "median_abs_response": np.median(abs(response)),
                "corr": np.corrcoef(marg.T)[0, 1],
            }
    (a.out / "operating.json").write_text(
        json.dumps(summary, indent=2, default=lambda x: x.item())
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ["followup", "review", "out", "manifest"]:
        p.add_argument("--" + key, type=Path, required=key != "manifest")
    p.add_argument("--internal-only", action="store_true")
    analyze(p.parse_args())
