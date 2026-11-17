from typing import List, Optional, Tuple, Union
import os
import numpy as np
from PIL import Image
from scipy.linalg import sqrtm
from src.vision.clip_utils import compute_image_embeddings, clip_similarity
from src.config import resolve_image_path, load_config


def compute_stats(embeddings: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Computes mean vector and covariance matrix of embeddings."""
    mu = np.mean(embeddings, axis=0)
    sigma = np.cov(embeddings, rowvar=False)
    return mu, sigma


def frechet_distance(
    mu1: np.ndarray, sigma1: np.ndarray, mu2: np.ndarray, sigma2: np.ndarray
) -> float:
    """
    Computes Fréchet distance between two multivariate Gaussians.
    d^2 = ||mu1 - mu2||^2 + Tr(sigma1 + sigma2 - 2*sqrt(sigma1*sigma2))
    """
    diff = mu1 - mu2
    covmean = sqrtm(sigma1 @ sigma2)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    fd = diff.dot(diff) + np.trace(sigma1 + sigma2 - 2 * covmean)
    return float(max(0.0, fd))


def compute_fcd_for_generated(
    generated_paths: List[str], real_stats_path: Optional[str] = None
) -> float:
    """
    Computes Fréchet CLIP Distance (FCD) between generated images and reference dataset.
    """
    if not generated_paths:
        return 0.0

    if real_stats_path is None:
        cfg = load_config()
        real_stats_path = cfg.get("paths", {}).get("real_stats_npz", "data/real_stats.npz")

    resolved_stats_path = resolve_image_path(real_stats_path)
    if not os.path.exists(resolved_stats_path):
        print(f"Warning: Real stats file not found at {resolved_stats_path}")
        return 0.0

    try:
        real_stats = np.load(resolved_stats_path)
        mu_real = real_stats["mu"]
        sigma_real = real_stats["sigma"]

        gen_embeddings = compute_image_embeddings(generated_paths)
        if len(gen_embeddings) < 2:
            return 0.0

        mu_gen, sigma_gen = compute_stats(gen_embeddings)
        fcd = frechet_distance(mu_real, sigma_real, mu_gen, sigma_gen)
        return round(float(fcd), 3)
    except Exception as e:
        print(f"Error computing FCD: {e}")
        return 0.0


def compute_single_image_realism(
    image_input: Union[str, Image.Image]
) -> float:
    """
    Vision-based realism score for a single image (0 to 100) using CLIP prompt contrast.
    """
    realistic_prompt = "a sharp realistic high quality photograph"
    unrealistic_prompt = "a distorted unrealistic blurry image with artifacts and AI glitches"

    sim_real = clip_similarity(realistic_prompt, image_input)
    sim_fake = clip_similarity(unrealistic_prompt, image_input)

    # Scale difference (typically in range -0.3 to +0.3) into 0-100
    raw_score = (sim_real - sim_fake) * 100.0
    # Center around 50 for zero difference
    scaled_score = 50.0 + (raw_score * 2.5)
    return round(float(max(0.0, min(100.0, scaled_score))), 2)
