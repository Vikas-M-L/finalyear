from typing import Any, Dict, List, Set, Tuple, Optional
from src.vision.model_loader import get_spacy_nlp
from src.config import load_config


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

    a_lower = a.lower().strip()
    b_lower = b.lower().strip()

    if b_lower in generic_words:
        return False

    # Substring match
    if a_lower in b_lower or b_lower in a_lower:
        return True

    # Semantic vector similarity via spaCy
    nlp = get_spacy_nlp()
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
            is_similar_object(iobj, pobj, generic_words, sim_threshold)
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
