"""
Generate mixed dataset containing real COCO images and distorted/synthetic images
for testing hallucination and adherence pipelines.
"""

import os
import random
import numpy as np
import pandas as pd
import requests
from PIL import Image, ImageDraw, ImageFilter

# -----------------------------
# DIRECTORIES
# -----------------------------
os.makedirs("data/real", exist_ok=True)
os.makedirs("data/generated", exist_ok=True)

# -----------------------------
# STEP 1: DOWNLOAD REAL IMAGES
# -----------------------------
print("Downloading real sample images...")

real_urls = [
    "http://images.cocodataset.org/val2017/000000039769.jpg",
    "http://images.cocodataset.org/val2017/000000397133.jpg",
    "http://images.cocodataset.org/val2017/000000252219.jpg",
    "http://images.cocodataset.org/val2017/000000168337.jpg",
    "http://images.cocodataset.org/val2017/000000009448.jpg",
]

for i, url in enumerate(real_urls):
    try:
        resp = requests.get(url, timeout=10)
        if resp.status_code == 200:
            with open(f"data/real/real_{i}.jpg", "wb") as f:
                f.write(resp.content)
    except Exception as e:
        print(f"Skipping url {url}: {e}")

print("Real images ready.")

# -----------------------------
# STEP 2: CREATE GENERATED / DISTORTED IMAGES
# -----------------------------
print("Generating synthetic distorted images...")


def add_noise(img: Image.Image) -> Image.Image:
    arr = np.array(img)
    noise = np.random.normal(0, 25, arr.shape).astype(np.int16)
    noisy = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(noisy)


def distort_image(img: Image.Image) -> Image.Image:
    return img.transform(
        img.size,
        Image.AFFINE,
        (1, 0.2 * random.random(), 0, 0.2 * random.random(), 1, 0),
        resample=Image.BICUBIC,
    )


def blur_patch(img: Image.Image) -> Image.Image:
    w, h = img.size
    x1 = random.randint(0, max(1, w // 2))
    y1 = random.randint(0, max(1, h // 2))
    x2 = min(w, x1 + random.randint(50, 100))
    y2 = min(h, y1 + random.randint(50, 100))

    patch = img.crop((x1, y1, x2, y2)).filter(ImageFilter.GaussianBlur(8))
    img.paste(patch, (x1, y1))
    return img


for i in range(5):
    base = np.tile(np.linspace(50, 200, 256).astype(np.uint8), (256, 1))
    img = np.stack([base, base, base], axis=2)
    img_pil = Image.fromarray(img)

    img_pil = add_noise(img_pil)
    img_pil = distort_image(img_pil)
    img_pil = blur_patch(img_pil)

    draw = ImageDraw.Draw(img_pil)
    for _ in range(3):
        x1 = random.randint(0, 200)
        y1 = random.randint(0, 200)
        x2 = min(256, x1 + random.randint(20, 60))
        y2 = min(256, y1 + random.randint(20, 60))
        draw.rectangle([x1, y1, x2, y2], outline="white", width=2)

    img_pil.save(f"data/generated/gen_{i}.jpg")

print("Generated synthetic images ready.")

# -----------------------------
# STEP 3: CREATE MIXED CSV
# -----------------------------
print("Creating mixed dataset CSV...")
records = []

real_prompts = [
    "a realistic photo of a cat sitting",
    "a realistic photo of people in a room",
    "a realistic photo of a car on the road",
    "a realistic photo of a dog playing",
    "a realistic photo of a person standing",
]

real_files = sorted(os.listdir("data/real")) if os.path.exists("data/real") else []
for i, f in enumerate(real_files):
    records.append({
        "prompt": real_prompts[i % len(real_prompts)],
        "image_path": f"data/real/{f}",
        "type": "real",
    })

generated_prompts = [
    "a realistic photo of a human face",
    "a person standing outdoors in natural lighting",
    "a dog sitting on grass in daylight",
    "a car parked on a city street",
    "a child playing in a park",
]

gen_files = sorted(os.listdir("data/generated")) if os.path.exists("data/generated") else []
for i, f in enumerate(gen_files):
    records.append({
        "prompt": generated_prompts[i % len(generated_prompts)],
        "image_path": f"data/generated/{f}",
        "type": "synthetic",
    })

df = pd.DataFrame(records)
out_csv = "data/mixed_dataset.csv"
df.to_csv(out_csv, index=False)
print(f"Mixed dataset saved to {out_csv} ({len(df)} samples).")
