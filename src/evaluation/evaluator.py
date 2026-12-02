from time import perf_counter
from typing import Any, Callable, Dict, Optional, Union
from PIL import Image

from src.config import load_config, resolve_image_path
from src.nlp.prompt_parser import parse_prompt
from src.vision.captioning import generate_caption
from src.vision.model_loader import get_captioning_warning
from src.vision.clip_utils import clip_similarities
from src.vision.anatomy import detect_human_anomalies
from src.evaluation.metrics import semantic_object_match, is_similar_object
from src.evaluation.realism import REALISTIC_PROMPT, UNREALISTIC_PROMPT, realism_from_similarities


COLOR_KEYWORDS = ["red", "green", "blue", "yellow", "black", "white", "orange", "purple", "pink", "brown", "gold", "silver"]
NORMAL_ANATOMY_PROMPT = "a realistic natural human body and anatomically correct hands"
ABNORMAL_ANATOMY_PROMPT = "a distorted human hand with extra, missing, deformed fingers and anatomy errors"
EVALUATION_VERSION = "3.6-caption-context"


def structural_anomaly_score(image_input: Union[str, Image.Image]) -> float:
    """Detects hand/limb structural anomalies via CLIP contrast."""
    scores = clip_similarities([NORMAL_ANATOMY_PROMPT, ABNORMAL_ANATOMY_PROMPT], image_input)
    return scores[ABNORMAL_ANATOMY_PROMPT] - scores[NORMAL_ANATOMY_PROMPT]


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
    progress_callback: Optional[Callable[[str], None]] = None,
    include_grounding: bool = False,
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
    timings = {}
    stage_name = None
    stage_start = perf_counter()

    def progress(name):
        nonlocal stage_name, stage_start
        now = perf_counter()
        if stage_name is not None:
            timings[stage_name] = round(now - stage_start, 3)
        stage_name, stage_start = name, now
        if progress_callback is not None:
            progress_callback(name)

    # 1. Resolve image path
    progress("Loading image")
    resolved_path = resolve_image_path(image_input) if isinstance(image_input, str) else ""
    if isinstance(image_input, str):
        with Image.open(resolved_path) as source:
            image = source.convert("RGB")
    else:
        image = image_input if image_input.mode == "RGB" else image_input.convert("RGB")

    # 2. Parse prompt and generate caption
    progress("Parsing prompt")
    parsed_prompt = parse_prompt(prompt)
    prompt_objects = parsed_prompt.get("objects", [])
    prompt_attrs = parsed_prompt.get("attributes", [])

    progress("Generating caption (BLIP)")
    caption = generate_caption(image)
    warnings = [get_captioning_warning()] if get_captioning_warning() else []
    if caption.startswith(("Captioning failed:", "Error loading image")):
        warnings.append(caption)
    progress("Parsing caption")
    image_objects = parse_prompt(caption).get("objects", [])

    anatomy_res = {}
    if include_anatomy:
        progress("Checking landmarks (MediaPipe)")
        anatomy_res = detect_human_anomalies(image)
        if not anatomy_res.get("mediapipe_available", True):
            warnings.append("MediaPipe is unavailable; landmark checks were skipped.")
    visual_objects = anatomy_res.get("detected_objects", [])
    detections = []
    detection_status = "not_requested"
    if include_grounding and not prompt_objects:
        detection_status = "no_objects"
    if include_grounding and prompt_objects:
        progress("Checking requested objects (OWL-ViT)")
        try:
            from src.vision.object_grounding import detect_requested_objects
            detections = detect_requested_objects(image, prompt_objects, include_weak=True)
            detection_status = "complete"
            if len(prompt_objects) > 20:
                warnings.append("Object detection checked only the first 20 requested objects.")
        except Exception as exc:
            detection_status = "unavailable"
            warnings.append(f"Object detection was unavailable: {exc}")
    detector_objects = [detection["object"] for detection in detections
                        if detection.get("confidence_level", "detection") == "detection"]
    evidence_objects = list(dict.fromkeys(image_objects + visual_objects + detector_objects))
    progress("Matching objects")

    # 3. Semantic object matching
    matched, unverified, _ = semantic_object_match(
        prompt_objects, evidence_objects, generic_words=generic_words, sim_threshold=sim_threshold
    )
    _, _, extra = semantic_object_match(
        prompt_objects, image_objects, generic_words=generic_words, sim_threshold=sim_threshold
    )
    # A gendered description can refer to the requested chef, but it does not
    # establish the occupation. Keep chef unverified unless other evidence supports it.
    chef_attributes = set(parsed_prompt.get("object_attributes", {}).get("chef", []))
    if "chef" in prompt_objects:
        compatible_people = ({"man"} if "male" in chef_attributes else set()) | (
            {"woman"} if "female" in chef_attributes else set())
        extra = [obj for obj in extra if obj not in compatible_people]
    # Caption omissions do not establish that an object is absent from the image.
    missing = []
    if unverified:
        warnings.append("Some prompt details are not verified by the caption or landmarks; caption omissions do not establish absence.")
    detector_only = [obj for obj in matched if obj in detector_objects and
                     not any(is_similar_object(obj, other, generic_words, sim_threshold)
                             for other in image_objects + visual_objects)]
    if detector_only:
        warnings.append("Object detector matches are tentative and should be visually reviewed.")
    if any(d.get("confidence_level") == "review candidate" and d["object"] in unverified for d in detections):
        warnings.append("Low-confidence object regions are review candidates; the associated prompt details remain unverified.")

    # 4. Attribute / Color alignment
    color_mismatches = 0
    object_attributes = parsed_prompt.get("object_attributes", {obj: prompt_attrs for obj in prompt_objects})
    object_colors = {obj: [value for value in object_attributes.get(obj, []) if value in COLOR_KEYWORDS]
                     for obj in prompt_objects}
    clip_prompts = [
        prompt, NORMAL_ANATOMY_PROMPT, ABNORMAL_ANATOMY_PROMPT,
        REALISTIC_PROMPT, UNREALISTIC_PROMPT,
    ]
    for obj in prompt_objects:
        for color in object_colors[obj]:
            clip_prompts.append(f"a {color} {obj}")
            clip_prompts.extend(
                f"a {alt_color} {obj}" for alt_color in COLOR_KEYWORDS[:6] if alt_color != color
            )
    progress("Loading CLIP and scoring image")
    similarities = clip_similarities(clip_prompts, image)
    for obj in prompt_objects:
        for color in object_colors[obj]:
            correct_phrase = f"a {color} {obj}"
            for alt_color in COLOR_KEYWORDS[:6]:
                if alt_color != color:
                    alt_phrase = f"a {alt_color} {obj}"
                    sim_corr = similarities[correct_phrase]
                    sim_alt = similarities[alt_phrase]
                    if (sim_alt - sim_corr) > 0.05:
                        color_mismatches += 1
                        break

    # 5. Structural check via CLIP
    struct_score = similarities[ABNORMAL_ANATOMY_PROMPT] - similarities[NORMAL_ANATOMY_PROMPT]
    human_context = any(
        obj in {"person", "man", "woman", "boy", "girl", "child", "hand", "face", "body"}
        for obj in evidence_objects + prompt_objects
    )
    struct_violation = 1 if human_context and struct_score > 0.05 else 0
    if struct_violation:
        warnings.append("CLIP suggests a possible structural difference; this is not a verified anatomical error.")
    if color_mismatches:
        warnings.append("CLIP suggests possible color differences that need visual review.")

    # 6. Realism check
    realism_score = realism_from_similarities(
        similarities[REALISTIC_PROMPT], similarities[UNREALISTIC_PROMPT]
    )

    # 7. Base Hallucination Penalties
    # Unverified details and additional caption content are review information,
    # not confirmed missing objects or hallucinated image content.
    missing_pen = 0
    extra_pen = 0
    color_pen = color_mismatches * penalties_cfg.get("color_mismatch", 20)
    struct_pen = struct_violation * penalties_cfg.get("structural_violation", 15)

    bad_cap = is_bad_caption(caption, min_words=eval_cfg.get("bad_caption_word_threshold", 4))
    bad_cap_pen = penalties_cfg.get("bad_caption", 40) if bad_cap else 0

    clip_score = similarities[prompt]
    low_clip_pen = (
        penalties_cfg.get("low_clip", 30)
        if clip_score < eval_cfg.get("clip_min_threshold", 0.20)
        else 0
    )
    if low_clip_pen:
        warnings.append("Image-text alignment is weak; review the image and prompt together.")
    if bad_cap:
        warnings.append("The caption is limited or invalid; object assessment may be incomplete.")

    total_hallucination_penalty = (
        missing_pen + extra_pen + color_pen + struct_pen + bad_cap_pen + low_clip_pen
    )
    base_hallucination_score = max(0.0, min(100.0, 100.0 - total_hallucination_penalty))

    # 8. Human Anatomy check (MediaPipe)
    anatomy_details = anatomy_res.get("details", [])
    anatomy_anomaly_score = anatomy_res.get("anomaly_score", 0.0)
    anatomy_assessed = bool(include_anatomy and anatomy_res.get("mediapipe_available", True)
                           and anatomy_res.get("anatomy_scoring_supported", True))
    final_hallucination_score = base_hallucination_score

    if anatomy_assessed:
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
    progress("Finalizing scores")
    precision = sum(any(is_similar_object(pobj, iobj, generic_words, sim_threshold)
                        for pobj in prompt_objects) for iobj in image_objects) / max(len(image_objects), 1)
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
    hallucination_indicators = []
    if color_mismatches:
        hallucination_indicators.append(f"Possible color differences in {color_mismatches} object comparison(s) (CLIP).")
    if struct_violation:
        hallucination_indicators.append("Possible structural inconsistency suggested by CLIP contrast.")
    if low_clip_pen:
        hallucination_indicators.append("Weak alignment between the image and the requested prompt (CLIP).")
    if anatomy_assessed and anatomy_anomaly_score > 0:
        hallucination_indicators.append("An anatomy scoring model returned a review signal.")
    if hallucination_indicators:
        hallucination_status = "possible"
    elif unverified or warnings or not prompt_objects:
        hallucination_status = "inconclusive"
    else:
        hallucination_status = "no_indicators"
    timings[stage_name] = round(perf_counter() - stage_start, 3)

    return {
        "prompt": prompt,
        "image_path": resolved_path or (image_input if isinstance(image_input, str) else "uploaded_image"),
        "caption": caption,
        "clip_score": round(clip_score, 3),
        "adherence_score": adherence_score,
        "base_hallucination_score": round(base_hallucination_score, 2),
        "hallucination_score": round(final_hallucination_score, 2),
        "hallucination_status": hallucination_status,
        "hallucination_indicators": hallucination_indicators,
        "realism_score": realism_score,
        "final_score": final_score,
        "matched": matched,
        "missing": missing,
        "extra": extra,
        "color_mismatches": color_mismatches,
        "anatomy_anomaly_score": round(anatomy_anomaly_score, 3),
        "anatomy_details": ", ".join(anatomy_details) if anatomy_details else "No landmark observations",
        "anatomy_assessed": anatomy_assessed,
        "unverified": unverified,
        "object_detections": detections,
        "object_detection_status": detection_status,
        "review_required": bool(unverified or warnings or color_mismatches or struct_violation or not prompt_objects),
        "object_evidence": {
            obj: ("caption" if any(is_similar_object(obj, observed, generic_words, sim_threshold)
                                   for observed in image_objects) else
                  "landmarks" if any(is_similar_object(obj, observed, generic_words, sim_threshold)
                                     for observed in visual_objects) else "object detector (tentative)")
            for obj in matched
        },
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "warnings": warnings,
        "timings": timings,
    }
