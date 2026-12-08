"""Build external reciprocal probes from the What'sUp authors' controlled photographs."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from urllib.parse import quote
import requests
from photo_pairs import REPO, REV


def prepare(photos, output):
    horizontal = json.loads((photos / "pairs.json").read_text())
    url = f"https://huggingface.co/api/datasets/{REPO}/revision/{REV}"
    resp = requests.get(url, timeout=45)
    resp.raise_for_status()
    available = {r["rfilename"] for r in resp.json()["siblings"]}
    result = []

    def record(task, key, view, source, positive, negative):
        result.append(
            dict(
                task=task,
                pair=key,
                view=view,
                source=source,
                filename=Path(source).name,
                pos=positive,
                neg=negative,
            )
        )

    subjects = defaultdict(list)
    eligible = []
    for r in horizontal:
        source = r["source"]
        obj, landmark = Path(r["pair"]).stem.split("_left_of_")
        o = obj.replace("-", " ")
        landmark_name = landmark.replace("-", " ")
        side = r["side"]
        other = "right" if side == "left" else "left"
        record("horizontal", r["pair"], side, source, r["pos"], r["neg"])
        record(
            "horizontal_alt",
            r["pair"],
            side,
            source,
            f"The {landmark_name} is to the {other} of the {o}.",
            f"The {landmark_name} is to the {side} of the {o}.",
        )
        if side == "left":
            subjects[landmark].append((obj, source))
            if all(
                source.replace("_left_of_", f"_{s}_") in available
                for s in ["on", "under"]
            ):
                eligible.append((source, o, landmark_name))
    for src, o, landmark_name in sorted(
        eligible, key=lambda v: sha256(("vertical-1" + v[0]).encode()).digest()
    )[:24]:
        for side, other in [("on", "under"), ("under", "on")]:
            record(
                "vertical",
                src,
                side,
                src.replace("_left_of_", f"_{side}_"),
                f"The {o} is {side} the {landmark_name}.",
                f"The {o} is {other} the {landmark_name}.",
            )
    for landmark_name, items in sorted(subjects.items()):
        items = sorted(items)
        for (o1, s1), (o2, s2) in zip(items[::2], items[1::2]):
            c1 = f"The foreground object beside the {landmark_name.replace('-', ' ')} is a {o1.replace('-', ' ')}."
            c2 = f"The foreground object beside the {landmark_name.replace('-', ' ')} is a {o2.replace('-', ' ')}."
            for side, src, pos, neg in [("first", s1, c1, c2), ("second", s2, c2, c1)]:
                record("identity", s1 + "|" + s2, side, src, pos, neg)
    assert sum(r["task"] == "vertical" for r in result) == 48

    def fetch(src):
        dest = photos / Path(src).name
        if not dest.exists():
            resp = requests.get(
                f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/{quote(src)}",
                timeout=90,
            )
            resp.raise_for_status()
            dest.write_bytes(resp.content)
        return src, sha256(dest.read_bytes()).hexdigest()

    with ThreadPoolExecutor(max_workers=6) as pool:
        digests = dict(pool.map(fetch, sorted({r["source"] for r in result})))
    for r in result:
        r["sha256"] = digests[r["source"]]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf8")
    print(len(digests), "distinct images;", len(result), "comparisons.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("photos", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    prepare(a.photos, a.output)
