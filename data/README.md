# Data Directory

This folder contains the datasets, benchmarks, and precomputed embeddings for the Hallucination & Prompt Adherence evaluation framework.

## Files & Datasets

- `dataset.csv`: Primary DiffusionDB dataset containing 1,000 synthetic prompt-image pairs.
- `mixed_dataset.csv`: Evaluation dataset containing balanced real COCO and distorted synthetic samples.
- `finger_test_dataset.csv`: Anatomical benchmark dataset for human hand / finger hallucination checks.
- `finger_test/`: Reference images for hand anomaly testing.
- `real_stats.npz`: Precomputed CLIP embedding mean ($\mu$) and covariance ($\Sigma$) matrices from COCO val2017 for calculating Fréchet CLIP Distance (FCD).

## Image Resolution & Fallback Path

Images in `dataset.csv` point to relative paths (e.g. `data/images/0.png`).
The system uses `src.config.resolve_image_path()`, which automatically resolves paths in this order:
1. Local `data/images/` inside this project
2. Global or fallback location: `D:/halluncation/genai_hallucination_v2/data`
3. Custom paths specified in `config/settings.yaml`

This avoids unnecessary disk space duplication while allowing standalone local datasets.
