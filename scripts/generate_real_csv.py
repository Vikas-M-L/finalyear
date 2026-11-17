"""
Generates reference CSV dataset for real images by computing captions using BLIP.
"""

import os
import sys
from pathlib import Path
import pandas as pd

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.vision.captioning import generate_caption
from src.config import resolve_image_path

real_folder = "data/real_images"
resolved_folder = resolve_image_path(real_folder)

data = []
print(f"Scanning images in: {resolved_folder}...")

if not os.path.exists(resolved_folder):
    print(f"Error: Directory {resolved_folder} does not exist.")
    sys.exit(1)

valid_files = [
    f for f in os.listdir(resolved_folder)
    if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
]
print(f"Found {len(valid_files)} images. Generating BLIP captions...")

for idx, file in enumerate(valid_files):
    image_path = os.path.join(resolved_folder, file)
    try:
        caption = generate_caption(image_path)
        print(f"[{idx+1}/{len(valid_files)}] {file} -> {caption}")
        data.append({
            "prompt": caption,
            "image_path": f"data/real_images/{file}",
        })
    except Exception as e:
        print(f"Error processing {file}: {e}")

df = pd.DataFrame(data)
output_path = "data/real_dataset.csv"
df.to_csv(output_path, index=False)
print(f"\nReal dataset CSV saved to {output_path} ({len(df)} records).")
