"""Run from the project root. Inputs and output paths are command-line options."""

from pathlib import Path
from PIL import Image, ImageDraw
import numpy as np
import csv, json, hashlib, random, os, sys, argparse
import torch
from transformers import AutoModel, AutoProcessor
from huggingface_hub import snapshot_download
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, str(Path.cwd()))
from src.config import resolve_image_path

MODELS = {
    "B32": "openai/clip-vit-base-patch32",
    "L14": "openai/clip-vit-large-patch14",
    "SigLIP": "google/siglip-base-patch16-224",
}


def sha(st):
    return hashlib.sha256(st.encode()).hexdigest()


def readcsv(p):
    with open(p, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def dumpcsv(p, rows):
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def select_sugar(src, coco):
    used = set()
    out = []
    for cat in ("replace_obj", "replace_att", "replace_rel"):
        data = json.loads((src / (cat + ".json")).read_text())
        sample = sorted(data.items(), key=lambda kv: sha("202612|" + cat + "|" + kv[0]))
        n = 0
        for k, r in sample:
            name = r["filename"]
            if name in used or not (coco / name).is_file():
                continue
            used.add(name)
            out.append(
                dict(
                    cat=cat,
                    id=k,
                    image=str(coco / name),
                    filename=name,
                    pos=r["caption"],
                    neg=r["negative_caption"],
                    split="dev" if n < 40 else "test",
                )
            )
            n += 1
            if n == 80:
                break
        assert n == 80, (cat, n)
    return out


def shapes():
    palette = {
        "red": "#c52228",
        "blue": "#2850ae",
        "green": "#287344",
        "orange": "#d2711b",
    }

    def draw(icon, color, x, y, r, im):
        d = ImageDraw.Draw(im)
        box = [x - r, y - r, x + r, y + r]
        if icon == "square":
            d.rectangle(box, fill=palette[color])
        elif icon == "triangle":
            d.polygon([(x, y - r), (x - r, y + r), (x + r, y + r)], fill=palette[color])
        else:
            d.ellipse(box, fill=palette[color])

    out = []
    for typ in ("colour", "count", "relation"):
        for i in range(12):
            rng = random.Random("controlled-" + str(i))
            icon = ["square", "triangle", "circle"][i % 3]
            other = ["circle", "square", "triangle"][i % 3]
            cs = list(palette)
            rng.shuffle(cs)
            x = 112 + rng.randint(-6, 6)
            y = 112 + rng.randint(-10, 10)
            r = rng.randint(16, 23)
            for v in range(2):
                im = Image.new(
                    "RGB", (224, 224), ["#f8f6ed", "#e7e6e3", "#f5f1ed"][i % 3]
                )
                if typ == "colour":
                    draw(icon, cs[v], x, y, r * 2, im)
                    texts = [f"A {c} {icon}." for c in cs[:2]]
                elif typ == "count":
                    for xx in [x - 40, x + 40] if v == 0 else [x - 65, x, x + 65]:
                        draw(icon, cs[0], xx, y, r, im)
                    texts = [
                        f"There are {n} {cs[0]} {icon}s." for n in ("two", "three")
                    ]
                else:
                    draw(icon, cs[0], x + (-48 if v == 0 else 48), y, r, im)
                    draw(other, cs[1], x + (48 if v == 0 else -48), y, r, im)
                    texts = [
                        f"The {icon} is to the {side} of the {other}."
                        for side in ("left", "right")
                    ]
                out.append(
                    dict(
                        cat=typ,
                        id=f"{typ}-{i}-{v}",
                        image=im,
                        pos=texts[v],
                        neg=texts[1 - v],
                        family=i,
                    )
                )
    return out


def encode(model_id, gen, sugar, ctrl, out):
    revisions = {
        "openai/clip-vit-base-patch32": "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268",
        "openai/clip-vit-large-patch14": "32bd64288804d66eefd0ccbe215aa642df71cc41",
        "google/siglip-base-patch16-224": "7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed",
    }
    path = snapshot_download(
        model_id, revision=revisions[model_id], local_files_only=True
    )
    proc = AutoProcessor.from_pretrained(path, local_files_only=True)
    model = AutoModel.from_pretrained(path, local_files_only=True).eval()

    def vec(inputs, fn):
        with torch.inference_mode():
            a = fn(**inputs)
            a = getattr(a, "pooler_output", a)
            return torch.nn.functional.normalize(a, dim=-1).cpu().numpy()

    texts = list(
        dict.fromkeys(
            [r["prompt"] for r in gen]
            + [r[k] for r in sugar + ctrl for k in ("pos", "neg")]
        )
    )
    feat = {}
    ctx = model.config.text_config.max_position_embeddings
    for i in range(0, len(texts), 32):
        sub = texts[i : i + 32]
        inp = proc(
            text=sub,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=ctx,
        )
        if "siglip" in model_id:
            inp = {k: v for k, v in inp.items() if k == "input_ids"}
        feat.update(zip(sub, vec(inp, model.get_text_features)))
    all_images = [resolve_image_path(r["image_path"]) for r in gen] + [
        r["image"] for r in sugar + ctrl
    ]
    vectors = []
    for i in range(0, len(all_images), 6):
        ims = []
        for f in all_images[i : i + 6]:
            if isinstance(f, Image.Image):
                ims.append(f)
            else:
                with Image.open(f) as im:
                    ims.append(im.convert("RGB"))
        vectors.extend(
            vec(proc(images=ims, return_tensors="pt"), model.get_image_features)
        )
        if i % 120 == 0:
            print(model_id, i, "/", len(all_images), flush=True)
    v = np.array(vectors)
    s = v[: len(gen)] @ np.array([feat[r["prompt"]] for r in gen]).T
    n = len(gen)
    lex = TfidfVectorizer(ngram_range=(1, 2)).fit_transform([r["prompt"] for r in gen])
    l = (lex @ lex.T).toarray()
    nf, components = connected_components(l >= 0.50, directed=False)
    np.fill_diagonal(l, -1)
    h = l.argmax(1)
    records = []
    for i, r in enumerate(gen):
        p = s[i, i]
        records.append(
            dict(
                row=r["row"],
                lex_row=gen[h[i]]["row"],
                family=int(components[i]),
                pos=float(p),
                neg=float(s[i, h[i]]),
                uniform=float(sum(s[i] < p) / (n - 1)),
                rank=int(sum(s[i] >= p)),
                overlap=float(l[i, h[i]]),
            )
        )
    dumpcsv(out / "generated.csv", records)
    for tag, arr, start in [("sugar", sugar, n), ("controlled", ctrl, n + len(sugar))]:
        rr = []
        for j, r in enumerate(arr):
            item = {k: val for k, val in r.items() if k != "image"}
            item.update(
                pos_score=float(v[start + j] @ feat[r["pos"]]),
                neg_score=float(v[start + j] @ feat[r["neg"]]),
            )
            rr.append(item)
        dumpcsv(out / (tag + ".csv"), rr)
    (out / "checkpoint.txt").write_text(model_id + " " + Path(path).name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--coco", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--models", nargs="+", default=list(MODELS))
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    torch.set_num_threads(6)
    args.out.mkdir(exist_ok=True, parents=True)
    rows = readcsv("data/dataset.csv")
    gen = []
    seen = set()
    for i, r in enumerate(rows):
        key = " ".join(r["prompt"].casefold().split())
        if key and key not in seen:
            seen.add(key)
            gen.append(dict(row=i, **r))
    sugar = select_sugar(args.src, args.coco)
    ctrl = shapes()
    print("Selected:", len(gen), len(sugar), len(ctrl), flush=True)
    for alias in args.models:
        folder = args.out / alias
        folder.mkdir(exist_ok=True)
        encode(MODELS[alias], gen, sugar, ctrl, folder)


if __name__ == "__main__":
    main()
