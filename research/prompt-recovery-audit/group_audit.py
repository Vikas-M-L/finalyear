"""Group-weighted sensitivity analysis for the complete generated index. Run from the project root."""

import argparse
import csv
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, str(Path.cwd()))
from src.config import resolve_image_path
from src.vision.clip_utils import compute_image_embeddings
from src.vision.model_loader import get_clip_model
from src.vision.clip_utils import _feature_tensor


def main(out):
    source = list(csv.DictReader(open("data/dataset.csv", encoding="utf-8-sig")))
    groups = {}
    seen = {}
    items = []
    ambiguous = set()
    txt = []
    truncated = []
    for i, r in enumerate(source):
        t = r["prompt"].strip()
        key = " ".join(t.casefold().split())
        if not key:
            continue
        p = resolve_image_path(r["image_path"])
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            h = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
        if h in seen:
            if seen[h] != key:
                ambiguous.add(h)
            continue
        seen[h] = key
        if key not in groups:
            groups[key] = len(txt)
            txt.append(t)
        items.append((i, p, h, groups[key]))
    assert not ambiguous
    n = len(txt)
    m = len(items)
    model, proc, tok, device = get_clip_model()
    assert tok == "transformers_clip"
    context = model.config.text_config.max_position_embeddings
    T = []
    for i in range(0, n, 32):
        q = txt[i : i + 32]
        truncated.extend(
            [len(v) > context for v in proc.tokenizer(q, verbose=False)["input_ids"]]
        )
        ins = proc(
            text=q,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=context,
        ).to(device)
        with torch.inference_mode():
            f = _feature_tensor(model.get_text_features(**ins))
            T.extend((f / f.norm(dim=-1, keepdim=True)).cpu().numpy())
    V = []
    for i in range(0, m, 16):
        paths = [r[1] for r in items[i : i + 16]]
        f = compute_image_embeddings(paths, 8)
        assert len(f) == len(paths)
        V.extend(f)
        if i % 160 == 0:
            print("All-image audit", i, "/", m, flush=True)
    scores = np.array(V) @ np.array(T).T
    ix = np.arange(m)
    g = np.array([r[3] for r in items])
    pos = scores[ix, g]
    lex = TfidfVectorizer(ngram_range=(1, 2)).fit_transform(txt)
    L = (lex @ lex.T).toarray()
    np.fill_diagonal(L, -1)
    hard = L.argmax(1)
    # Use every alternative caption for the random-control expectation.
    oc = np.ones((m, n), bool)
    oc[ix, g] = False
    win = ((scores < pos[:, None]) & oc).sum(axis=1) / (n - 1)
    low = ((scores < 0.20) & oc).sum(axis=1) / (n - 1)
    rank = (scores >= pos[:, None]).sum(axis=1)
    hv = scores[ix, hard[g]]
    results = []
    for j, (idx, p, h, k) in enumerate(items):
        results.append(
            dict(
                source_row=idx,
                group=k,
                rgb_sha256=h,
                positive=float(pos[j]),
                lexical=float(hv[j]),
                lex_group=int(hard[k]),
                lexical_overlap=float(L[k, hard[k]]),
                rank=int(rank[j]),
                random_expected_win=float(win[j]),
                random_expected_low=float(low[j]),
                truncated=bool(truncated[k]),
            )
        )
    with (out / "group_rows.csv").open("w", newline="", encoding="utf8") as f:
        wr = csv.DictWriter(f, fieldnames=results[0])
        wr.writeheader()
        wr.writerows(results)

    def groupstats(v):
        a = np.array([np.mean(v[g == k]) for k in range(n)])
        rng = np.random.default_rng(2026)
        bs = a[rng.integers(n, size=(4000, n))].mean(axis=1)
        return [
            float(a.mean()),
            *map(float, np.quantile(bs, [0.025, 0.975])),
            float(np.mean(v)),
        ]

    measures = {
        "r1": rank == 1,
        "r5": rank <= 5,
        "random": win,
        "hard": pos > hv,
        "delta": win - (pos > hv),
        "pos_low": pos < 0.20,
        "hard_low": hv < 0.20,
        "random_low": low,
        "pos_mean": pos,
        "hard_mean": hv,
    }
    report = {k: groupstats(v) for k, v in measures.items()}
    report.update(
        raw=len(source),
        images=m,
        groups=n,
        max_group=int(max(Counter(g).values())),
        singleton=sum(v == 1 for v in Counter(g).values()),
        truncated=sum(truncated),
        no_overlap=int(sum(L[np.arange(n), hard] == 0)),
        comparisons=int(m * n),
    )
    (out / "group_summary.json").write_text(json.dumps(report, indent=2))
    print(report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="audit_results")
    out = Path(p.parse_args().out)
    out.mkdir(exist_ok=True, parents=True)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    torch.set_num_threads(min(6, os.cpu_count() or 1))
    main(out)
