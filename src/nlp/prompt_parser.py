from typing import Dict, List, Set
from src.vision.model_loader import get_spacy_nlp


def extract_objects_from_text(text: str) -> List[str]:
    """
    Extracts noun entities, including compound nouns (e.g. 'sports car', 'stop sign'),
    and single nouns from text using spaCy.
    """
    if not text or not text.strip():
        return []

    nlp = get_spacy_nlp()
    doc = nlp(text)

    objects: Set[str] = set()

    # Extract noun chunks (multi-word objects like 'teddy bear', 'sports car')
    for chunk in doc.noun_chunks:
        # Get head root lemma
        root = chunk.root
        if root.pos_ in ("NOUN", "PROPN"):
            # Clean chunk text: strip leading determiners/pronouns
            clean_words = [
                token.lemma_.lower()
                for token in chunk
                if token.pos_ in ("NOUN", "PROPN") and not token.is_stop
            ]
            if clean_words:
                objects.add(" ".join(clean_words))
            objects.add(root.lemma_.lower())

    # Fallback to individual nouns
    for token in doc:
        if token.pos_ in ("NOUN", "PROPN") and not token.is_stop and len(token.text) > 1:
            objects.add(token.lemma_.lower())

    return sorted(list(objects))


def extract_attributes_from_text(text: str) -> List[str]:
    """
    Extracts adjectives and descriptive attributes from text.
    """
    if not text or not text.strip():
        return []

    nlp = get_spacy_nlp()
    doc = nlp(text)

    attributes: Set[str] = set()
    for token in doc:
        if token.pos_ == "ADJ" and not token.is_stop:
            attributes.add(token.lemma_.lower())

    return sorted(list(attributes))


def parse_prompt(prompt: str) -> Dict[str, List[str]]:
    """
    Parses a prompt into objects and descriptive attributes.
    """
    return {
        "objects": extract_objects_from_text(prompt),
        "attributes": extract_attributes_from_text(prompt),
    }
