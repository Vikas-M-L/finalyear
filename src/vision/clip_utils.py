from typing import Dict, List, Union
import numpy as np
import torch
from PIL import Image
from src.vision.model_loader import get_clip_model
from src.config import resolve_image_path


def _feature_tensor(features):
    """Support tensor and pooled-output returns across Transformers versions."""
    return getattr(features, "pooler_output", features)


def clip_similarity(prompt: str, image_input: Union[str, Image.Image]) -> float:
    """Computes cosine similarity between a text prompt and an image."""
    return clip_similarities([prompt], image_input)[prompt]


def clip_similarities(
    prompts: List[str], image_input: Union[str, Image.Image], batch_size: int = 32
) -> Dict[str, float]:
    """Score multiple prompts with one image encoding and bounded text batches."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    prompts = list(dict.fromkeys(prompts))
    if not prompts:
        return {}
    scores = dict.fromkeys(prompts, 0.0)

    if isinstance(image_input, str):
        resolved_path = resolve_image_path(image_input)
        try:
            with Image.open(resolved_path) as source:
                image = source.convert("RGB")
        except Exception:
            return scores
    elif isinstance(image_input, Image.Image):
        image = image_input if image_input.mode == "RGB" else image_input.convert("RGB")
    else:
        return scores

    model, preprocess, tokenizer, device = get_clip_model()
    try:
        with torch.inference_mode():
            if tokenizer == "transformers_clip":
                inputs = preprocess(images=image, return_tensors="pt").to(device)
                image_features = _feature_tensor(model.get_image_features(**inputs))
            else:
                image_tensor = preprocess(image).unsqueeze(0).to(device)
                image_features = model.encode_image(image_tensor)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)

            for start in range(0, len(prompts), batch_size):
                batch = prompts[start : start + batch_size]
                if tokenizer == "transformers_clip":
                    inputs = preprocess(
                        text=batch, return_tensors="pt", padding=True, truncation=True,
                        max_length=model.config.text_config.max_position_embeddings,
                    ).to(device)
                    text_features = _feature_tensor(model.get_text_features(**inputs))
                else:
                    text_features = model.encode_text(tokenizer(batch).to(device))
                text_features = text_features / text_features.norm(dim=-1, keepdim=True)
                similarities = (image_features @ text_features.T).flatten().cpu().tolist()
                scores.update(zip(batch, similarities))

        return scores
    except Exception as e:
        print(f"Error computing CLIP similarity: {e}")
        return scores


def compute_image_embeddings(
    image_paths: List[str], batch_size: int = 32
) -> np.ndarray:
    """
    Batch-computes normalized CLIP image embeddings for a list of image paths.
    """
    model, preprocess, tokenizer, device = get_clip_model()
    embeddings: List[np.ndarray] = []

    for i in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[i : i + batch_size]
        valid_images = []

        for p in batch_paths:
            resolved = resolve_image_path(p)
            try:
                with Image.open(resolved) as source:
                    img = source.convert("RGB")
                valid_images.append(img)
            except Exception as e:
                print(f"Skipping unreadable image {p}: {e}")

        if not valid_images:
            continue

        with torch.inference_mode():
            if tokenizer == "transformers_clip":
                inputs = preprocess(images=valid_images, return_tensors="pt").to(device)
                emb = _feature_tensor(model.get_image_features(**inputs))
                emb = emb / emb.norm(dim=-1, keepdim=True)
            else:
                stacked = torch.stack([preprocess(img) for img in valid_images]).to(device)
                emb = model.encode_image(stacked)
                emb = emb / emb.norm(dim=-1, keepdim=True)

        embeddings.append(emb.cpu().numpy())

    if not embeddings:
        return np.empty((0, 512))

    return np.vstack(embeddings)
