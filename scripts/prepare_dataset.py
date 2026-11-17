"""
Downloads DiffusionDB samples and prepares the primary dataset.csv.
"""

import os
import sys
from pathlib import Path
import pandas as pd

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from datasets import load_dataset

print("Loading poloclub/diffusiondb (large_random_1k)...")
os.makedirs("data/images", exist_ok=True)

dataset = load_dataset(
    "poloclub/diffusiondb",
    "large_random_1k",
    split="train",
    trust_remote_code=True,
)

records = []
print(f"Loaded {len(dataset)} items. Saving images and building index...")

for idx, sample in enumerate(dataset):
    image = sample["image"]
    prompt = sample["prompt"]

    image_path = f"data/images/{idx}.png"
    if not os.path.exists(image_path):
        image.save(image_path)

    records.append({
        "id": idx,
        "prompt": prompt,
        "image_path": image_path,
        "category": "diffusiondb",
    })

    if (idx + 1) % 100 == 0:
        print(f"Processed {idx+1}/{len(dataset)}...")

df = pd.DataFrame(records)
df.to_csv("data/dataset.csv", index=False)
print("DiffusionDB dataset prepared successfully at data/dataset.csv")
