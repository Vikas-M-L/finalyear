"""Optional local open-vocabulary object detection.

Detections are evidence to review, not proof that an object is present or absent.
"""
from functools import lru_cache
from threading import RLock

import torch
from PIL import ImageDraw

from src.vision.model_loader import get_device

_LOCK = RLock()


@lru_cache(maxsize=1)
def _load_detector():
    from transformers import OwlViTForObjectDetection, OwlViTProcessor

    name = "google/owlvit-base-patch32"
    processor = OwlViTProcessor.from_pretrained(name, local_files_only=True)
    model = OwlViTForObjectDetection.from_pretrained(name, local_files_only=True)
    model = model.to(get_device()).eval()
    return processor, model


def detect_requested_objects(image, objects, threshold=0.25, max_objects=20, include_weak=False):
    """Return the strongest qualifying box per requested term, in image pixels."""
    requested = list(dict.fromkeys(objects))[:max_objects]
    if not requested:
        return []
    with _LOCK:
        processor, model = _load_detector()
        device = get_device()
        inputs = processor(text=[[f"a photo of a {obj}" for obj in requested]], images=image, return_tensors="pt").to(device)
        with torch.inference_mode():
            outputs = model(**inputs)
        sizes = torch.tensor([[image.height, image.width]], device=device)
        predictions = processor.image_processor.post_process_object_detection(
            outputs=outputs, threshold=min(0.10, threshold) if include_weak else threshold, target_sizes=sizes
        )[0]
        best = {}
        best_scores = {}
        for score, label, box in zip(predictions["scores"], predictions["labels"], predictions["boxes"]):
            index = int(label.item())
            if not 0 <= index < len(requested):
                continue
            confidence = float(score.item())
            name = requested[index]
            if name not in best or confidence > best_scores[name]:
                best_scores[name] = confidence
                best[name] = {"object": name, "confidence": round(confidence, 3),
                              "box": [round(float(value), 1) for value in box.tolist()]}
                if include_weak:
                    best[name]["confidence_level"] = "detection" if confidence >= threshold else "review candidate"
        return [best[name] for name in requested if name in best]


def draw_detections(image, detections):
    """Draw review boxes on a copy, preserving the input image."""
    annotated = image.copy().convert("RGB")
    draw = ImageDraw.Draw(annotated)
    for detection in detections:
        box = detection["box"]
        color = "#ffb020" if detection.get("confidence_level") == "review candidate" else "#00e5ff"
        draw.rectangle(box, outline=color, width=3)
        draw.text((box[0] + 3, box[1] + 3),
                  f"{detection['object']} {detection['confidence']:.2f}",
                  fill="#ffffff", stroke_width=2, stroke_fill="#000000")
    return annotated
