"""Combine blinded reviewer exports without overwriting their original judgments.
python score_labels.py coordinator/key.csv reviews_A.json reviews_B.json --out LABEL_OUTPUT
An optional adjudication export resolves disagreements only. No model-generated labels are used.
"""

import argparse, json, csv
from collections import Counter, defaultdict
from pathlib import Path


def load(f, ids):
    rows = json.loads(Path(f).read_text(encoding="utf-8-sig"))
    r = {x["id"]: x for x in rows}
    if set(r) != ids or len(rows) != len(ids):
        raise ValueError("Export IDs must match the coordinator key exactly.")
    if any(
        x["label"] not in ("supported", "contradicted", "unclear", "") for x in rows
    ):
        raise ValueError("Unknown label.")
    return r


def main():
    p = argparse.ArgumentParser()
    p.add_argument("key")
    p.add_argument("r1")
    p.add_argument("r2")
    p.add_argument("--adjudication")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    with open(args.key, encoding="utf-8-sig") as f:
        keys = list(csv.DictReader(f))
    ids = {r["id"] for r in keys}
    a = load(args.r1, ids)
    b = load(args.r2, ids)
    adj = load(args.adjudication, ids) if args.adjudication else {}
    users = [{r["reviewer"] for r in tab.values()} for tab in (a, b)]
    if any(len(s) != 1 or "" in s for s in users) or users[0] == users[1]:
        raise ValueError("Distinct nonempty reviewer IDs are required.")
    conf = Counter()
    pairs = defaultdict(dict)
    rows = []
    stats = Counter()
    for k in keys:
        i = k["id"]
        l = a[i]["label"]
        m = b[i]["label"]
        conf[(l or "blank", m or "blank")] += 1
        val = (
            l if l and l == m else (adj.get(i, {}).get("label", "") if l and m else "")
        )
        rows.append(dict(**k, reviewer_a=l, reviewer_b=m, final=val))
        pairs[k["image_id"]][k["role"]] = (
            val,
            float(k["source_score"]),
            float(k["alternative_score"]),
        )
    for c in pairs.values():
        pos, sp, sn = c["recorded"]
        neg = c["lexical"][0]
        bucket = "unresolved" if not (pos and neg) else (pos + " / " + neg)
        stats[bucket] += 1
        if {pos, neg} == {"supported", "contradicted"}:
            stats["directional_n"] += 1
            stats["directional_correct"] += int(
                (sp > sn and pos == "supported") or (sn > sp and neg == "supported")
            )
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "merged.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    n = sum(v for (x, y), v in conf.items() if "blank" not in (x, y))
    agree = sum(v for (x, y), v in conf.items() if x == y and x != "blank")
    (args.out / "label_summary.json").write_text(
        json.dumps(
            dict(
                agreement_n=n,
                agreements=agree,
                raw_agreement=agree / n if n else None,
                agreement_cells={x + " / " + y: v for (x, y), v in conf.items()},
                outcomes=stats,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
