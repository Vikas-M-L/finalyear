import pytest
from src.evaluation.metrics import compute_metrics, semantic_object_match, is_similar_object


def test_is_similar_object():
    assert is_similar_object("cat", "cat") is True
    assert is_similar_object("dog", "photo", generic_words=["photo"]) is False


def test_semantic_object_match():
    prompt_objs = ["cat", "couch", "tree"]
    image_objs = ["cat", "sofa", "bird"]

    matched, missing, extra = semantic_object_match(
        prompt_objs, image_objs, generic_words=["photo"], sim_threshold=0.8
    )

    assert "cat" in matched
    assert "tree" in missing
    assert "bird" in extra


def test_compute_metrics():
    prompt_objs = ["apple", "banana"]
    image_objs = ["apple", "orange"]

    metrics = compute_metrics(prompt_objs, image_objs)
    assert metrics["matched"] == ["apple"]
    assert metrics["missing"] == ["banana"]
    assert metrics["extra"] == ["orange"]
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.5
