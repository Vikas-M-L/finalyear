"""
Precomputes mean (mu) and covariance (sigma) of CLIP embeddings for baseline real images
to allow fast Fréchet CLIP Distance (FCD) calculation.
"""

import os
import sys
from pathlib import Path
import numpy as np

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.vision.clip_utils import compute_image_embeddings
from src.evaluation.realism import compute_stats
from src.config import resolve_image_path

real_folder = "data/real_images"
resolved_folder = resolve_image_path(real_folder)

if not os.path.exists(resolved_folder):
    print(f"Error: {resolved_folder} not found. Ensure real images are present.")
    sys.exit(1)

real_paths = [
    os.path.join(resolved_folder, f)
    for f in os.listdir(resolved_folder)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
]

print(f"Found {len(real_paths)} real images. Computing OpenCLIP embeddings...")
real_embeddings = compute_image_embeddings(real_paths, batch_size=32)

print(f"Computed embeddings shape: {real_embeddings.shape}")
mu_real, sigma_real = compute_stats(real_embeddings)

output_path = "data/real_stats.npz"
np.savez(output_path, mu=mu_real, sigma=sigma_real)
print(f"Saved precomputed stats to {output_path}")
