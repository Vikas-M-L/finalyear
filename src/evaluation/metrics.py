from typing import Any, Dict, List, Set, Tuple, Optional
from src.vision.model_loader import get_spacy_nlp
from src.config import load_config

OBJECT_ALIASES = {
    "couch": "sofa", "settee": "sofa", "automobile": "car", "auto": "car",
    "bike": "bicycle", "eyeglasses": "glasses", "spectacles": "glasses",
    "people": "person", "persons": "person", "clothes": "clothing",
    "outfit": "clothing", "attire": "clothing", "garment": "clothing",
    "street": "road", "pavement": "sidewalk",
}
OBJECT_PARENTS = {
    "woman": "person", "man": "person", "boy": "person", "girl": "person",
    "child": "person", "adult": "person", "baby": "person",
    "robe": "clothing", "dress": "clothing", "shirt": "clothing", "coat": "clothing",
    "jacket": "clothing", "trouser": "clothing", "skirt": "clothing",
    "shopping cart": "cart", "coffee table": "table", "sports car": "car",
    "golden retriever": "dog",
}


def canonical_object(value: str) -> str:
    value = " ".join(value.lower().strip().split())
    return OBJECT_ALIASES.get(value, value)


def is_similar_object(
    a: str,
    b: str,
    generic_words: Optional[List[str]] = None,
    sim_threshold: float = 0.85,
) -> bool:
    """
    Determines if two object descriptions match semantically.
    """
    if generic_words is None:
        cfg = load_config()
        generic_words = cfg.get("evaluation", {}).get("generic_words", [])

    a_lower = canonical_object(a)
    b_lower = canonical_object(b)
    ignored = {canonical_object(word) for word in generic_words}

    if not a_lower or not b_lower or a_lower in ignored or b_lower in ignored:
        return False

    if a_lower == b_lower:
        return True
    observed = b_lower
    while observed in OBJECT_PARENTS:
        observed = OBJECT_PARENTS[observed]
        if observed == a_lower:
            return True
    # A broad caption cannot verify a more specific requested class.
    if a_lower in OBJECT_PARENTS or b_lower in OBJECT_PARENTS:
        return False

    # Semantic vector similarity via spaCy
    nlp = get_spacy_nlp()
    if not getattr(getattr(nlp, "vocab", None), "vectors_length", 0):
        return False
    doc1 = nlp(a_lower)
    doc2 = nlp(b_lower)

    if doc1.vector_norm and doc2.vector_norm:
        return float(doc1.similarity(doc2)) > sim_threshold

    return False


def semantic_object_match(
    prompt_objects: List[str],
    image_objects: List[str],
    generic_words: Optional[List[str]] = None,
    sim_threshold: float = 0.85,
) -> Tuple[List[str], List[str], List[str]]:
    """
    Compares prompt objects against detected image objects.
    Returns (matched, missing, extra).
    """
    matched: List[str] = []
    missing: List[str] = []
    if generic_words is None:
        generic_words = load_config().get("evaluation", {}).get("generic_words", [])
    ignored = {canonical_object(word) for word in generic_words}
    prompt_objects = list(dict.fromkeys(obj for obj in prompt_objects if canonical_object(obj) not in ignored))
    image_objects = list(dict.fromkeys(obj for obj in image_objects if canonical_object(obj) not in ignored))

    for pobj in prompt_objects:
        if any(
            is_similar_object(pobj, iobj, generic_words, sim_threshold)
            for iobj in image_objects
        ):
            matched.append(pobj)
        else:
            missing.append(pobj)

    extra: List[str] = []
    for iobj in image_objects:
        if not any(
            is_similar_object(pobj, iobj, generic_words, sim_threshold)
            or is_similar_object(iobj, pobj, generic_words, sim_threshold)
            for pobj in prompt_objects
        ):
            extra.append(iobj)

    return matched, missing, extra


def compute_metrics(
    prompt_objs: List[str], image_objs: List[str]
) -> Dict[str, Any]:
    """
    Computes classic precision, recall, and hallucination rates.
    """
    prompt_set = set(prompt_objs)
    image_set = set(image_objs)

    matched = prompt_set & image_set
    missing = prompt_set - image_set
    extra = image_set - prompt_set

    precision = len(matched) / max(len(image_set), 1)
    recall = len(matched) / max(len(prompt_set), 1)

    hallucination_rate = len(extra) / max(len(image_set), 1)
    missing_rate = len(missing) / max(len(prompt_set), 1)

    return {
        "matched": sorted(list(matched)),
        "missing": sorted(list(missing)),
        "extra": sorted(list(extra)),
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "hallucination_rate": round(hallucination_rate, 3),
        "missing_rate": round(missing_rate, 3),
    }
