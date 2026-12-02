from types import SimpleNamespace

import pandas as pd
import pytest
from PIL import Image

from src.evaluation import evaluator
from src.evaluation.metrics import is_similar_object
from src.nlp.prompt_parser import parse_prompt
from src.reports.report_generator import compute_summary_statistics, generate_report
from src.vision import anatomy, model_loader


@pytest.mark.parametrize("prompt,caption,visual,matched,unverified", [
    ("A photograph of two tabby cats lying on a bright pink sofa.",
     "two cats sleeping on a couch", [], {"cat", "sofa"}, set()),
    ("An anime-style illustration of a woman with long dark hair wearing a red and white outfit in a stone alley.",
     "a woman in a red robe standing in an alley", [], {"woman", "outfit", "alley"}, {"hair"}),
    ("A boy wearing glasses holding up both open hands toward the camera.",
     "a boy with glasses on", ["hand", "face", "person"], {"boy", "glasses", "hand"}, set()),
    ("People walking on a city sidewalk beside blue construction panels and a shopping cart.",
     "a woman walking down the street", [], {"person"}, {"sidewalk", "panel", "shopping cart"}),
])
def test_user_examples_distinguish_matches_from_unverified_details(
    monkeypatch, prompt, caption, visual, matched, unverified
):
    monkeypatch.setattr(evaluator, "generate_caption", lambda _: caption)
    monkeypatch.setattr(evaluator, "get_captioning_warning", lambda: "")
    monkeypatch.setattr(evaluator, "clip_similarities", lambda prompts, _: dict.fromkeys(prompts, 0.3))
    monkeypatch.setattr(evaluator, "detect_human_anomalies", lambda _: {
        "mediapipe_available": True, "anatomy_scoring_supported": False,
        "detected_objects": visual, "details": ["Landmark observations"], "anomaly_score": 0.0,
    })
    result = evaluator.evaluate_sample(prompt, Image.new("RGB", (4, 4)))
    assert set(result["matched"]) == matched
    assert set(result["unverified"]) == unverified
    assert result["missing"] == []
    assert "couch" not in result["extra"]
    assert "robe" not in result["extra"]
    assert "woman" not in result["extra"]
    assert result["review_required"] is bool(unverified)
    assert result["anatomy_assessed"] is False
    assert result["base_hallucination_score"] == 100.0
    assert 0.0 <= result["precision"] <= 1.0
    if "hand" in matched:
        assert result["object_evidence"]["hand"] == "landmarks"


@pytest.mark.parametrize("expected,observed,match", [
    ("sofa", "couch", True), ("outfit", "robe", True), ("person", "woman", True),
    ("people", "boy", True), ("woman", "boy", False), ("boy", "person", False),
    ("shirt", "robe", False), ("cat", "dog", False), ("sidewalk", "street", False),
])
def test_object_relations_are_directional_and_do_not_merge_different_classes(expected, observed, match):
    assert is_similar_object(expected, observed, generic_words=[]) is match


def test_parser_keeps_objects_once_and_binds_color_to_its_object():
    parsed = parse_prompt("A photograph of two cats on a pink sofa beside a shopping cart.")
    assert set(parsed["objects"]) == {"cat", "sofa", "shopping cart"}
    assert "pink" in parsed["object_attributes"]["sofa"]
    assert "pink" not in parsed["object_attributes"]["cat"]
    assert "camera" not in parse_prompt("A boy holding his hands toward the camera.")["objects"]
    assert "camera" in parse_prompt("A boy holding a camera.")["objects"]


@pytest.mark.parametrize("prompt,caption,expected_extra", [
    ("a male chef making pizza", "a man making pizza", []),
    ("a female chef making pizza", "a woman making pizza", []),
    ("a female chef making pizza", "a man making pizza", ["man"]),
    ("a male chef making pizza", "a woman making pizza", ["woman"]),
])
def test_caption_person_may_refer_to_gendered_chef_without_verifying_occupation(monkeypatch, prompt, caption, expected_extra):
    monkeypatch.setattr(evaluator, "generate_caption", lambda _: caption)
    monkeypatch.setattr(evaluator, "get_captioning_warning", lambda: "")
    monkeypatch.setattr(evaluator, "clip_similarities", lambda prompts, _: dict.fromkeys(prompts, 0.3))
    result = evaluator.evaluate_sample(prompt, Image.new("RGB", (4, 4)), include_anatomy=False)
    assert result["extra"] == expected_extra
    assert "chef" in result["unverified"]
    assert "chef" not in result["matched"]


def test_low_projected_elbow_angles_are_observations_not_anomalies(monkeypatch):
    landmarks = [SimpleNamespace(x=0.0, y=0.0, visibility=1.0) for _ in range(33)]
    for shoulder, elbow, wrist in [(11, 13, 15), (12, 14, 16)]:
        landmarks[elbow].x = landmarks[elbow].y = 0.5
        landmarks[wrist].y = 0.1
    hands = SimpleNamespace(process=lambda _: SimpleNamespace(multi_hand_landmarks=[object(), object()]))
    pose = SimpleNamespace(process=lambda _: SimpleNamespace(pose_landmarks=SimpleNamespace(landmark=landmarks)))
    face = SimpleNamespace(process=lambda _: SimpleNamespace(multi_face_landmarks=[object()]))
    monkeypatch.setattr(anatomy, "get_mediapipe_models", lambda: (hands, pose, face, True))
    result = anatomy.detect_human_anomalies(Image.new("RGB", (4, 4)))
    assert result["hand_count"] == 2
    assert "hand" in result["detected_objects"]
    assert result["anomaly_score"] == 0.0
    assert result["extra_limbs"] is False
    assert result["anatomy_scoring_supported"] is False
    assert any("elbow projection" in detail for detail in result["details"])
    assert all("Unnatural" not in detail and "extended fingers" not in detail for detail in result["details"])


def test_unverified_records_are_not_counted_as_clean_even_with_high_scores():
    report = generate_report([{
        "hallucination_score": 100.0, "review_required": True,
        "matched": ["person"], "missing": [], "unverified": ["shopping cart"], "extra": [],
    }])
    assert report.iloc[0]["unverified"] == "shopping cart"
    assert compute_summary_statistics(report)["clean_samples"] == 0


def test_model_status_uses_loaded_state_without_loading_weights(monkeypatch):
    monkeypatch.setattr(model_loader, "_CLIP_MODEL", object())
    monkeypatch.setattr(model_loader, "_BLIP_MODEL", object())
    monkeypatch.setattr(model_loader, "_SPACY_NLP", object())
    monkeypatch.setattr(model_loader, "_MEDIAPIPE_AVAILABLE", True)
    assert set(model_loader.get_model_status().values()) == {"Loaded"}


@pytest.mark.parametrize("caption,clip_score,expected_status", [
    ("a photograph of a car", 0.3, "no_indicators"),
    ("a photograph of a dog", 0.05, "possible"),
    ("a photograph of a dog", 0.3, "inconclusive"),
])
def test_hallucination_assessment_has_positive_negative_and_uncertain_controls(
    monkeypatch, caption, clip_score, expected_status
):
    from src.reports.assessment import hallucination_assessment

    monkeypatch.setattr(evaluator, "generate_caption", lambda _: caption)
    monkeypatch.setattr(evaluator, "get_captioning_warning", lambda: "")
    monkeypatch.setattr(evaluator, "clip_similarities", lambda prompts, _: dict.fromkeys(prompts, clip_score))
    result = evaluator.evaluate_sample("a car", Image.new("RGB", (4, 4)), include_anatomy=False)
    assert result["hallucination_status"] == expected_status
    label, indicators, status = hallucination_assessment(result)
    assert status == expected_status
    assert label
    assert bool(indicators) is (expected_status == "possible")
