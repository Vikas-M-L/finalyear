"""Single-caption controls, reciprocal photos and an independently trained ITM head."""

import argparse
import json
import os
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from huggingface_hub import snapshot_download
from transformers import (
    AutoModel,
    AutoProcessor,
    BlipForImageTextRetrieval,
    BlipProcessor,
)
from experiment import MODELS, read, write

BANK = [
    "A photograph.",
    "An image of a scene.",
    "A view of the surroundings.",
    "Objects are visible.",
    "A scene with people.",
    "A scene without people.",
    "An indoor setting.",
    "An outdoor setting.",
    "A close-up view.",
    "A wide view.",
    "Something in the foreground.",
    "Something in the background.",
]


def batch_images(paths):
    images = []
    for p in paths:
        with Image.open(p) as image:
            images.append(image.convert("RGB"))
    return images


@torch.inference_mode()
def embeddings(args, alias):
    rows = read(args.followup / (alias + "_scores.csv"))
    photos = json.loads((args.photos / "pairs.json").read_text())
    revision = (args.pilot / alias / "checkpoint.txt").read_text().split()[1]
    snap = snapshot_download(MODELS[alias], revision=revision, local_files_only=True)
    proc = AutoProcessor.from_pretrained(snap, local_files_only=True)
    model = AutoModel.from_pretrained(snap, local_files_only=True).eval()

    def normalized(value):
        return (
            torch.nn.functional.normalize(
                getattr(value, "pooler_output", value), dim=-1
            )
            .cpu()
            .numpy()
        )

    phrases = list(
        dict.fromkeys(BANK + [r[k] for r in rows + photos for k in ("pos", "neg")])
    )
    bank = {}
    for i in range(0, len(phrases), 32):
        batch = phrases[i : i + 32]
        inp = proc(
            text=batch,
            padding="max_length",
            truncation=True,
            max_length=model.config.text_config.max_position_embeddings,
            return_tensors="pt",
        )
        if alias == "SigLIP":
            inp = {"input_ids": inp["input_ids"]}
        bank.update(zip(batch, normalized(model.get_text_features(**inp))))
    paths = [args.coco / r["filename"] for r in rows] + [
        args.photos / r["filename"] for r in photos
    ]
    emb = []
    for i in range(0, len(paths), 6):
        inputs = proc(images=batch_images(paths[i : i + 6]), return_tensors="pt")
        emb.extend(normalized(model.get_image_features(**inputs)))
        if i % 120 == 0:
            print(alias, i, "of", len(paths), flush=True)
    v = np.stack(emb[: len(rows)])
    p, n = [np.stack([bank[r[k]] for r in rows]) for k in ("pos", "neg")]
    for mat, col in [(p, "pos_score"), (n, "neg_score")]:
        np.testing.assert_allclose(
            (v * mat).sum(1), [float(r[col]) for r in rows], rtol=0, atol=2e-5
        )
    offsets = v @ np.mean([bank[t] for t in BANK], axis=0)
    np.savez_compressed(
        args.out / (alias + "_controls.npz"),
        image=v,
        positive=p,
        negative=n,
        offset=offsets,
        filename=[r["filename"] for r in rows],
    )
    results = []
    for i, r in enumerate(photos):
        image = emb[len(rows) + i]
        results.append(
            dict(
                **r,
                pos_score=float(image @ bank[r["pos"]]),
                neg_score=float(image @ bank[r["neg"]]),
            )
        )
    write(args.out / (alias + "_photos.csv"), results)
    if alias == "SigLIP":
        scale = float(model.logit_scale.exp().item())
        bias = float(model.logit_bias.item())
        (args.out / "siglip_native.json").write_text(
            json.dumps(dict(scale=scale, bias=bias, cosine_cutoff=-bias / scale))
        )


@torch.inference_mode()
def itm(args):
    rows = read(args.followup / "B32_scores.csv")
    proc = BlipProcessor.from_pretrained(args.itm, local_files_only=True)
    model = BlipForImageTextRetrieval.from_pretrained(
        args.itm, local_files_only=True
    ).eval()
    result = []
    for i in range(0, len(rows), 4):
        batch = rows[i : i + 4]
        pics = batch_images([args.coco / r["filename"] for r in batch])
        # Standard BLIP matching head, with each image's patch embeddings reused for both captions.
        vis = model.vision_model(
            pixel_values=proc.image_processor(
                images=pics, return_tensors="pt"
            ).pixel_values
        ).last_hidden_state.repeat_interleave(2, dim=0)
        text = proc.tokenizer(
            [r[k] for r in batch for k in ("pos", "neg")],
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        features = model.text_encoder(
            input_ids=text.input_ids,
            attention_mask=text.attention_mask,
            encoder_hidden_states=vis,
            encoder_attention_mask=torch.ones(vis.shape[:2], dtype=torch.long),
        )
        scores = (
            model.itm_head(features.last_hidden_state[:, 0])
            .softmax(-1)[:, 1]
            .reshape(-1, 2)
            .numpy()
        )
        if i == 0:
            # Verify batched reuse against the model's public forward path with the same tokens.
            full = model(
                pixel_values=proc.image_processor(
                    images=[im for im in pics for _ in range(2)], return_tensors="pt"
                ).pixel_values,
                input_ids=text.input_ids,
                attention_mask=text.attention_mask,
                use_itm_head=True,
            )
            np.testing.assert_allclose(
                scores,
                full.itm_score.softmax(-1)[:, 1].reshape(-1, 2).numpy(),
                atol=1e-5,
            )
        for row, values in zip(batch, scores):
            result.append(
                {
                    **{k: row[k] for k in ["filename", "cat", "split"]},
                    "pos_score": float(values[0]),
                    "neg_score": float(values[1]),
                }
            )
        if i % 80 == 0:
            print("BLIP ITM", i, "of", len(rows), flush=True)
    write(args.out / "BLIP_ITM.csv", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ["followup", "pilot", "coco", "photos", "out", "itm"]:
        p.add_argument("--" + name, type=Path, required=name != "itm")
    p.add_argument(
        "--models",
        nargs="+",
        choices=["B32", "SigLIP", "ITM"],
        default=["B32", "SigLIP"],
    )
    a = p.parse_args()
    if "ITM" in a.models and a.itm is None:
        p.error("--itm is required when scoring the BLIP matching model")
    a.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(6)
    os.environ["HF_DEACTIVATE_ASYNC_LOAD"] = "1"
    for name in a.models:
        if name == "ITM":
            itm(a)
        else:
            embeddings(a, name)
