from typing import Any, Dict, List, Optional, Union
import os
from PIL import Image

from src.config import load_config, resolve_image_path
from src.nlp.prompt_parser import parse_prompt, extract_objects_from_text, extract_attributes_from_text
from src.vision.captioning import generate_caption
from src.vision.clip_utils import clip_similarity
from src.vision.anatomy import detect_human_anomalies
from src.evaluation.metrics import semantic_object_match
from src.evaluation.realism import compute_single_image_realism


COLOR_KEYWORDS = ["red", "green", "blue", "yellow", "black", "white", "orange", "purple", "pink", "brown", "gold", "silver"]


def structural_anomaly_score(image_input: Union[str, Image.Image]) -> float:
    """Detects hand/limb structural anomalies via CLIP contrast."""
    normal_prompt = "a realistic natural human body and anatomically correct hands"
    abnormal_prompt = "a distorted human hand with extra, missing, deformed fingers and anatomy errors"

    sim_normal = clip_similarity(normal_prompt, image_input)
    sim_abnormal = clip_similarity(abnormal_prompt, image_input)

    return sim_abnormal - sim_normal


def is_bad_caption(caption: str, min_words: int = 4) -> bool:
    """Checks whether the BLIP caption is broken, degenerate, or empty."""
    cleaned = caption.lower().strip()
    words = cleaned.split()
    if len(words) < min_words:
        return True
    if cleaned.count("photo") > 2 or cleaned.count("image") > 2:
        return True
    return False


def evaluate_sample(
    prompt: str,
    image_input: Union[str, Image.Image],
    include_anatomy: bool = True,
) -> Dict[str, Any]:
    """
    Evaluates a single prompt-image pair across Adherence, Hallucination, and Realism.
    Returns comprehensive metrics and detailed explanation signals.
    """
    cfg = load_config()
    eval_cfg = cfg.get("evaluation", {})
    weights_cfg = eval_cfg.get("weights", {})
    penalties_cfg = eval_cfg.get("penalties", {})
    generic_words = eval_cfg.get("generic_words", ["photo", "image", "picture"])
    sim_threshold = eval_cfg.get("sim_threshold", 0.85)

    # 1. Resolve image path
    resolved_path = resolve_image_path(image_input) if isinstance(image_input, str) else ""

    # 2. Parse prompt and generate caption
    parsed_prompt = parse_prompt(prompt)
    prompt_objects = parsed_prompt.get("objects", [])
    prompt_attrs = parsed_prompt.get("attributes", [])

    caption = generate_caption(image_input)
    image_objects = extract_objects_from_text(caption)
    image_attrs = extract_attributes_from_text(caption)

    # 3. Semantic object matching
    matched, missing, extra = semantic_object_match(
        prompt_objects, image_objects, generic_words=generic_words, sim_threshold=sim_threshold
    )

    # 4. Attribute / Color alignment
    color_mismatches = 0
    prompt_colors = [a for a in prompt_attrs if a in COLOR_KEYWORDS]
    for obj in prompt_objects:
        for color in prompt_colors:
            correct_phrase = f"a {color} {obj}"
            for alt_color in COLOR_KEYWORDS[:6]:
                if alt_color != color:
                    alt_phrase = f"a {alt_color} {obj}"
                    sim_corr = clip_similarity(correct_phrase, image_input)
                    sim_alt = clip_similarity(alt_phrase, image_input)
                    if (sim_alt - sim_corr) > 0.05:
                        color_mismatches += 1
                        break

    # 5. Structural check via CLIP
    struct_score = structural_anomaly_score(image_input)
    struct_violation = 1 if struct_score > 0.05 else 0

    # 6. Realism check
    realism_score = compute_single_image_realism(image_input)

    # 7. Base Hallucination Penalties
    missing_pen = len(missing) * penalties_cfg.get("missing_object", 20)
    extra_pen = len(extra) * penalties_cfg.get("extra_object", 12)
    color_pen = color_mismatches * penalties_cfg.get("color_mismatch", 20)
    struct_pen = struct_violation * penalties_cfg.get("structural_violation", 15)

    bad_cap = is_bad_caption(caption, min_words=eval_cfg.get("bad_caption_word_threshold", 4))
    bad_cap_pen = penalties_cfg.get("bad_caption", 40) if bad_cap else 0

    clip_score = clip_similarity(prompt, image_input)
    low_clip_pen = (
        penalties_cfg.get("low_clip", 30)
        if clip_score < eval_cfg.get("clip_min_threshold", 0.20)
        else 0
    )

    total_hallucination_penalty = (
        missing_pen + extra_pen + color_pen + struct_pen + bad_cap_pen + low_clip_pen
    )
    base_hallucination_score = max(0.0, min(100.0, 100.0 - total_hallucination_penalty))

    # 8. Human Anatomy check (MediaPipe)
    anatomy_details = []
    anatomy_anomaly_score = 0.0
    final_hallucination_score = base_hallucination_score

    if include_anatomy:
        anatomy_res = detect_human_anomalies(image_input)
        anatomy_anomaly_score = anatomy_res.get("anomaly_score", 0.0)
        anatomy_details = anatomy_res.get("details", [])

        # Check if prompt or image contains human/person/face
        human_keywords = ["person", "human", "man", "woman", "girl", "boy", "hand", "face", "portrait"]
        is_human_context = any(k in prompt.lower() for k in human_keywords) or any(k in caption.lower() for k in human_keywords)

        if is_human_context or anatomy_anomaly_score > 0:
            # Scale anatomy score to 0-100 (100 = perfect, 0 = deformed)
            anatomy_clean_score = max(0.0, 100.0 - (anatomy_anomaly_score * 100.0))
            blend_w = eval_cfg.get("anatomy", {}).get("blend_weight", 0.40)
            final_hallucination_score = round(
                (1.0 - blend_w) * base_hallucination_score + blend_w * anatomy_clean_score,
                2,
            )

    # 9. Prompt Adherence Score (0 to 100)
    precision = len(matched) / max(len(image_objects), 1)
    recall = len(matched) / max(len(prompt_objects), 1)
    normalized_clip = max(0.0, clip_score)

    adherence_score = (
        0.4 * recall + 0.3 * precision + 0.3 * normalized_clip
    ) * 100.0
    adherence_score = round(max(0.0, min(100.0, adherence_score)), 2)

    # 10. Final Composite Score
    w_adh = weights_cfg.get("adherence_weight", 0.33333)
    w_hall = weights_cfg.get("hallucination_weight", 0.33333)
    w_real = weights_cfg.get("realism_weight", 0.33334)

    final_score = (
        w_adh * adherence_score
        + w_hall * final_hallucination_score
        + w_real * realism_score
    )
    final_score = round(max(0.0, min(100.0, final_score)), 2)

    return {
        "prompt": prompt,
        "image_path": resolved_path or (image_input if isinstance(image_input, str) else "uploaded_image"),
        "caption": caption,
        "clip_score": round(clip_score, 3),
        "adherence_score": adherence_score,
        "base_hallucination_score": round(base_hallucination_score, 2),
        "hallucination_score": round(final_hallucination_score, 2),
        "realism_score": realism_score,
        "final_score": final_score,
        "matched": matched,
        "missing": missing,
        "extra": extra,
        "color_mismatches": color_mismatches,
        "anatomy_anomaly_score": round(anatomy_anomaly_score, 3),
        "anatomy_details": ", ".join(anatomy_details) if anatomy_details else "None detected",
        "precision": round(precision, 3),
        "recall": round(recall, 3),
    }
