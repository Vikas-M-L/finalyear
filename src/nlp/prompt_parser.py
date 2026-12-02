from typing import Any, Dict, List, Set
from src.vision.model_loader import get_spacy_nlp

MEDIUM_WORDS = {
    "photo", "photograph", "photography", "image", "picture", "illustration",
    "style", "art", "artwork", "drawing", "painting", "render", "rendering",
    "shot", "view", "quality", "resolution", "detail", "lighting", "anime",
}
OBJECT_COMPOUNDS = {
    "shopping cart", "coffee table", "sports car", "golden retriever", "teddy bear",
    "fire hydrant", "traffic light", "stop sign", "cell phone", "tennis racket",
}


def _object_name(token) -> str:
    text = token.text.lower()
    if text in {"glasses", "eyeglasses", "spectacles"}:
        return "glasses"
    if text in {"people", "persons"}:
        return "person"
    return token.lemma_.lower()


def _is_object(token) -> bool:
    if token.pos_ not in ("NOUN", "PROPN") or token.is_stop or _object_name(token) in MEDIUM_WORDS:
        return False
    # A viewpoint instruction does not request a camera inside the image.
    if _object_name(token) == "camera" and (
        token.head.lemma_.lower() in {"toward", "towards", "into", "face"}
        or (token.head.lemma_.lower() == "at" and token.head.head.lemma_.lower() in {"look", "stare"})
    ):
        return False
    return True


def _object_roots(doc):
    for token in doc:
        if _is_object(token) and token.dep_ != "compound":
            words = [child for child in token.children if child.dep_ == "compound"] + [token]
            phrase = " ".join(_object_name(word) for word in sorted(words, key=lambda word: word.i))
            yield token, phrase if phrase in OBJECT_COMPOUNDS else _object_name(token)


def extract_objects_from_text(text: str) -> List[str]:
    """
    Extracts noun entities, including compound nouns (e.g. 'sports car', 'stop sign'),
    and single nouns from text using spaCy.
    """
    if not text or not text.strip():
        return []

    nlp = get_spacy_nlp()
    doc = nlp(text)
    return _objects_from_doc(doc)


def _objects_from_doc(doc) -> List[str]:
    return sorted({name for _, name in _object_roots(doc)})


def _object_attributes(doc) -> Dict[str, List[str]]:
    attributes = {}
    for root, name in _object_roots(doc):
        values = set(attributes.get(name, []))
        for child in root.children:
            if child.dep_ == "amod":
                values.add(child.lemma_.lower())
                values.update(token.lemma_.lower() for token in child.conjuncts if token.pos_ == "ADJ")
        attributes[name] = sorted(values)
    return attributes


def extract_attributes_from_text(text: str) -> List[str]:
    """
    Extracts adjectives and descriptive attributes from text.
    """
    if not text or not text.strip():
        return []

    nlp = get_spacy_nlp()
    doc = nlp(text)
    return _attributes_from_doc(doc)


def _attributes_from_doc(doc) -> List[str]:
    attributes: Set[str] = set()
    for token in doc:
        if token.pos_ == "ADJ" and not token.is_stop:
            attributes.add(token.lemma_.lower())

    return sorted(list(attributes))


def parse_prompt(prompt: str) -> Dict[str, Any]:
    """
    Parses a prompt into objects and descriptive attributes.
    """
    if not prompt or not prompt.strip():
        return {"objects": [], "attributes": [], "object_attributes": {}}
    doc = get_spacy_nlp()(prompt)
    return {
        "objects": _objects_from_doc(doc), "attributes": _attributes_from_doc(doc),
        "object_attributes": _object_attributes(doc),
    }
