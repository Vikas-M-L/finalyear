from typing import Union
from PIL import Image
import torch
from src.vision.model_loader import get_blip_model
from src.config import resolve_image_path


def generate_caption(
    image_input: Union[str, Image.Image], max_new_tokens: int = 40
) -> str:
    """
    Generates a natural language caption for an image using BLIP.
    image_input can be a filepath (string) or an existing PIL Image.
    """
    if isinstance(image_input, str):
        resolved_path = resolve_image_path(image_input)
        try:
            image = Image.open(resolved_path).convert("RGB")
        except Exception as e:
            return f"Error loading image ({e})"
    elif isinstance(image_input, Image.Image):
        image = image_input.convert("RGB")
    else:
        return "Invalid image input"

    processor, model, device = get_blip_model()
    if processor is None or model is None:
        return "a photograph of the subject"

    try:
        inputs = processor(image, return_tensors="pt").to(device)

        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=max_new_tokens)

        caption = processor.decode(output[0], skip_special_tokens=True)
        return caption.strip()
    except Exception as e:
        return f"Captioning failed: {e}"
