"""Score the pinned What'sUp probes without fitting any parameters."""

import argparse
import json
import os
from pathlib import Path
import numpy as np
import torch
from transformers import (
    AutoModel,
    AutoProcessor,
    BlipForImageTextRetrieval,
    BlipProcessor,
)
from huggingface_hub import snapshot_download
from controls import batch_images
from experiment import MODELS, read, write


@torch.inference_mode()
def score(a, tag):
    rows = json.loads((a.out / "probes.json").read_text())
    names = list(dict.fromkeys(r["filename"] for r in rows))
    bank = {}
    if tag == "ITM":
        proc = BlipProcessor.from_pretrained(a.itm, local_files_only=True)
        model = BlipForImageTextRetrieval.from_pretrained(
            a.itm, local_files_only=True
        ).eval()
    else:
        revision = (a.pilot / tag / "checkpoint.txt").read_text().split()[1]
        snap = snapshot_download(MODELS[tag], revision=revision, local_files_only=True)
        proc = AutoProcessor.from_pretrained(snap, local_files_only=True)
        model = AutoModel.from_pretrained(snap, local_files_only=True).eval()

        def norm(value):
            return torch.nn.functional.normalize(
                getattr(value, "pooler_output", value), dim=-1
            )

        texts = list(dict.fromkeys(r[k] for r in rows for k in ("pos", "neg")))
        for i in range(0, len(texts), 32):
            batch = texts[i : i + 32]
            t = proc(
                text=batch,
                padding="max_length",
                truncation=True,
                max_length=model.config.text_config.max_position_embeddings,
                return_tensors="pt",
            )
            if tag == "SigLIP":
                t = {"input_ids": t["input_ids"]}
            bank.update(zip(batch, norm(model.get_text_features(**t))))
    result = []
    for i in range(0, len(names), 4):
        batch = names[i : i + 4]
        pics = batch_images([a.photos / n for n in batch])
        sub = [r for r in rows if r["filename"] in batch]
        if tag == "ITM":
            vis = model.vision_model(
                pixel_values=proc.image_processor(
                    images=pics, return_tensors="pt"
                ).pixel_values
            ).last_hidden_state
            indices = [batch.index(r["filename"]) for r in sub for _ in range(2)]
            text = proc.tokenizer(
                [r[k] for r in sub for k in ("pos", "neg")],
                padding=True,
                truncation=True,
                return_tensors="pt",
            )
            v = vis[indices]
            enc = model.text_encoder(
                input_ids=text.input_ids,
                attention_mask=text.attention_mask,
                encoder_hidden_states=v,
                encoder_attention_mask=torch.ones(v.shape[:2], dtype=torch.long),
            )
            values = (
                model.itm_head(enc.last_hidden_state[:, 0])
                .softmax(-1)[:, 1]
                .reshape(-1, 2)
                .numpy()
            )
        else:
            vis = norm(
                model.get_image_features(**proc(images=pics, return_tensors="pt"))
            )
            values = [
                [
                    float(vis[batch.index(r["filename"])] @ bank[r[k]])
                    for k in ("pos", "neg")
                ]
                for r in sub
            ]
        result.extend(
            dict(**r, pos_score=float(v[0]), neg_score=float(v[1]))
            for r, v in zip(sub, values)
        )
        if i % 48 == 0:
            print(tag, i, "/", len(names), flush=True)
    if tag != "ITM":
        old = {r["filename"]: r for r in read(a.review / (tag + "_photos.csv"))}
        for row in result:
            if row["task"] == "horizontal":
                for k in ["pos_score", "neg_score"]:
                    np.testing.assert_allclose(
                        row[k], float(old[row["filename"]][k]), rtol=0, atol=2e-5
                    )
    write(a.out / (tag + "_external.csv"), result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ["pilot", "review", "photos", "itm", "out"]:
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--models", nargs="+", default=["ITM", "B32", "SigLIP"])
    a = p.parse_args()
    os.environ["HF_DEACTIVATE_ASYNC_LOAD"] = "1"
    torch.set_num_threads(6)
    for m in a.models:
        score(a, m)
