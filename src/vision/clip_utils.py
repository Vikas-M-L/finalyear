from typing import List, Union
import numpy as np
import torch
from PIL import Image
from src.vision.model_loader import get_clip_model
from src.config import resolve_image_path


def clip_similarity(prompt: str, image_input: Union[str, Image.Image]) -> float:
    """
    Computes cosine similarity between text prompt and image using OpenCLIP or transformers.
    """
    model, preprocess, tokenizer, device = get_clip_model()

    if isinstance(image_input, str):
        resolved_path = resolve_image_path(image_input)
        try:
            image = Image.open(resolved_path).convert("RGB")
        except Exception:
            return 0.0
    elif isinstance(image_input, Image.Image):
        image = image_input.convert("RGB")
    else:
        return 0.0

    try:
        if tokenizer == "transformers_clip":
            # Transformers pipeline
            inputs = preprocess(text=[prompt], images=image, return_tensors="pt", padding=True).to(device)
            with torch.no_grad():
                outputs = model(**inputs)
                image_features = outputs.image_embeds
                text_features = outputs.text_embeds
                image_features /= image_features.norm(dim=-1, keepdim=True)
                text_features /= text_features.norm(dim=-1, keepdim=True)
                similarity = (image_features @ text_features.T).item()
            return float(similarity)
        else:
            # OpenCLIP pipeline
            image_tensor = preprocess(image).unsqueeze(0).to(device)
            text_tensor = tokenizer([prompt]).to(device)

            with torch.no_grad():
                image_features = model.encode_image(image_tensor)
                text_features = model.encode_text(text_tensor)

                image_features /= image_features.norm(dim=-1, keepdim=True)
                text_features /= text_features.norm(dim=-1, keepdim=True)

                similarity = (image_features @ text_features.T).item()
            return float(similarity)
    except Exception as e:
        print(f"Error computing CLIP similarity: {e}")
        return 0.0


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
                img = Image.open(resolved).convert("RGB")
                valid_images.append(img)
            except Exception as e:
                print(f"Skipping unreadable image {p}: {e}")

        if not valid_images:
            continue

        with torch.no_grad():
            if tokenizer == "transformers_clip":
                inputs = preprocess(images=valid_images, return_tensors="pt").to(device)
                emb = model.get_image_features(**inputs)
                emb = emb / emb.norm(dim=-1, keepdim=True)
            else:
                stacked = torch.stack([preprocess(img) for img in valid_images]).to(device)
                emb = model.encode_image(stacked)
                emb = emb / emb.norm(dim=-1, keepdim=True)

        embeddings.append(emb.cpu().numpy())

    if not embeddings:
        return np.empty((0, 512))

    return np.vstack(embeddings)
