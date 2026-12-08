"""Frozen follow-up protocol. Run from the extracted release, with local COCO and model weights."""

from pathlib import Path
import argparse, csv, hashlib, json, random, os
import numpy as np
from PIL import Image, ImageDraw
import torch
from transformers import AutoModel, AutoProcessor
from huggingface_hub import snapshot_download

MODELS = {
    "B32": "openai/clip-vit-base-patch32",
    "L14": "openai/clip-vit-large-patch14",
    "SigLIP": "google/siglip-base-patch16-224",
}


def read(p):
    with open(p, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write(p, rows):
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def select(pilot, labels, coco):
    used = {x["filename"] for x in pilot}
    seen = {" ".join(x[k].casefold().split()) for x in pilot for k in ["pos", "neg"]}
    out = []
    for kind in ["replace_obj", "replace_att", "replace_rel"]:
        source = json.loads((labels / (kind + ".json")).read_text())
        count = 0
        for k in sorted(
            source,
            key=lambda id: hashlib.sha256(
                ("replicate-v2|" + kind + "|" + id).encode()
            ).digest(),
        ):
            v = source[k]
            fn = v["filename"]
            x = v["caption"]
            y = v["negative_caption"]
            keys = {" ".join(a.casefold().split()) for a in [x, y]}
            if fn in used or keys & seen or len(keys) != 2 or not (coco / fn).is_file():
                continue
            used.add(fn)
            seen.update(keys)
            out.append(dict(cat=kind, id=k, filename=fn, pos=x, neg=y, split="fresh"))
            count += 1
            if count == 120:
                break
        assert count == 120
    return [{k: r[k] for k in out[0]} for r in pilot if r["split"] == "dev"] + out


def scenes():
    palette = {
        "red": "#c52228",
        "blue": "#2850ae",
        "green": "#287344",
        "orange": "#d2711b",
    }
    for layout, n in [("original", 12), ("varied", 24)]:
        for i in range(n):
            rng = random.Random(
                ("controlled-" if layout == "original" else "layout-v2-") + str(i)
            )
            a = ["square", "triangle", "circle"][i % 3]
            b = ["circle", "square", "triangle"][i % 3]
            if layout == "varied" and i % 2:
                a, b = b, a
            colors = list(palette)
            rng.shuffle(colors)
            x = 112 + rng.randint(-6, 6)
            y = 112 + rng.randint(-10, 10)
            size = rng.randint(16, 23)
            distance = 48 if layout == "original" else rng.randint(38, 75)
            ya, yb = (
                (y, y)
                if layout == "original"
                else (y + rng.randint(-28, 28), y + rng.randint(-28, 28))
            )
            sa, sb = (
                (size, size)
                if layout == "original"
                else (rng.randint(15, 29), rng.randint(15, 29))
            )
            for side in range(2):
                im = Image.new(
                    "RGB", (224, 224), ["#f8f6ed", "#e7e6e3", "#f5f1ed"][i % 3]
                )
                d = ImageDraw.Draw(im)
                for icon, c, cx, cy, sz in [
                    (a, colors[0], x + (2 * side - 1) * distance, ya, sa),
                    (b, colors[1], x - (2 * side - 1) * distance, yb, sb),
                ]:
                    box = (cx - sz, cy - sz, cx + sz, cy + sz)
                    if icon == "triangle":
                        d.polygon(
                            [(cx, cy - sz), (cx - sz, cy + sz), (cx + sz, cy + sz)],
                            fill=palette[c],
                        )
                    elif icon == "square":
                        d.rectangle(box, fill=palette[c])
                    else:
                        d.ellipse(box, fill=palette[c])
                descriptors = []
                for flag in [side, 1 - side]:
                    l, r = (a, b) if flag == 0 else (b, a)
                    descriptors.append(
                        [
                            f"The {a} is to the {['left', 'right'][flag]} of the {b}.",
                            f"From left to right: a {l}, then a {r}.",
                            f"The {b} is on the {['right', 'left'][flag]} side of the {a}.",
                        ]
                    )
                yield im, layout, i, side, descriptors


def encode(alias, revision, rows, coco, folder):
    model_id = MODELS[alias]
    snap = snapshot_download(model_id, revision=revision, local_files_only=True)
    proc = AutoProcessor.from_pretrained(snap, local_files_only=True)
    model = AutoModel.from_pretrained(snap, local_files_only=True).eval()
    stimuli = list(scenes())
    text = list(
        dict.fromkeys(
            [r[k] for r in rows for k in ["pos", "neg"]]
            + [t for *_, pairs in stimuli for desc in pairs for t in desc]
        )
    )

    def features(inp, fn):
        with torch.inference_mode():
            a = fn(**inp)
            return (
                torch.nn.functional.normalize(getattr(a, "pooler_output", a), dim=-1)
                .cpu()
                .numpy()
            )

    bank = {}
    for i in range(0, len(text), 32):
        batch = text[i : i + 32]
        inp = proc(
            text=batch,
            padding="max_length",
            truncation=True,
            max_length=model.config.text_config.max_position_embeddings,
            return_tensors="pt",
        )
        if alias == "SigLIP":
            inp = {"input_ids": inp["input_ids"]}
        bank.update(zip(batch, features(inp, model.get_text_features)))
    emb = []
    images = [coco / r["filename"] for r in rows] + [s[0] for s in stimuli]
    for i in range(0, len(images), 6):
        b = []
        for item in images[i : i + 6]:
            if isinstance(item, Path):
                with Image.open(item) as im:
                    b.append(im.convert("RGB"))
            else:
                b.append(item)
        emb.extend(
            features(proc(images=b, return_tensors="pt"), model.get_image_features)
        )
        if i % 120 == 0:
            print(alias, i, "of", len(images), flush=True)
    vi = np.array(emb[: len(rows)])
    P = np.array([bank[r["pos"]] for r in rows])
    N = np.array([bank[r["neg"]] for r in rows])
    dev = np.array([r["split"] == "dev" for r in rows])
    nd = int(dev.sum())
    vi_sum = vi[dev].sum(0)
    pt_sum = P[dev].sum(0)
    res = []
    for i, r in enumerate(rows):
        den = nd - int(dev[i])
        vref = (vi_sum - int(dev[i]) * vi[i]) / den
        tref = (pt_sum - int(dev[i]) * P[i]) / den
        # Dot product after centering both embeddings. At evaluation time needs only one caption.
        vp = vi[i] - vref
        item = dict(r)
        for prefix, vec in [("pos", P[i]), ("neg", N[i])]:
            item[prefix + "_score"] = float(vi[i] @ vec)
            item[prefix + "_center"] = float(vp @ (vec - tref))
        res.append(item)
    write(folder / (alias + "_scores.csv"), res)
    ctrl = []
    for k, (_, layout, i, side, pairs) in enumerate(stimuli):
        for t in range(3):
            v = emb[len(rows) + k]
            pos = pairs[0][t]
            neg = pairs[1][t]
            ctrl.append(
                dict(
                    layout=layout,
                    config=i,
                    side=side,
                    template=t,
                    pos=pos,
                    neg=neg,
                    pos_score=float(v @ bank[pos]),
                    neg_score=float(v @ bank[neg]),
                )
            )
    write(folder / (alias + "_spatial.csv"), ctrl)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--previous", type=Path, required=True)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--coco", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--models", nargs="+", default=list(MODELS))
    a = p.parse_args()
    torch.set_num_threads(6)
    os.environ["HF_HUB_OFFLINE"] = "1"
    a.out.mkdir(parents=True, exist_ok=True)
    rows = select(read(a.previous / "B32/sugar.csv"), a.labels, a.coco)
    for alias in a.models:
        revision = (a.previous / alias / "checkpoint.txt").read_text().split()[1]
        encode(alias, revision, rows, a.coco, a.out)


if __name__ == "__main__":
    main()
