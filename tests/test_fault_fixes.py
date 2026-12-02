from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src import config
from src.evaluation import evaluator, metrics, realism
from src.reports.report_generator import compute_summary_statistics
from src.vision import anatomy


def test_nested_config_overrides_preserve_defaults_and_app_cache(tmp_path, monkeypatch):
    defaults = deepcopy(config.DEFAULT_CONFIG)
    cached = {"existing": "configuration"}
    monkeypatch.setattr(config, "_CONFIG_CACHE", cached)
    overrides = tmp_path / "overrides.yaml"
    overrides.write_text("evaluation:\n  anatomy:\n    blend_weight: 0.2\n", encoding="utf-8")
    loaded = config.load_config(str(overrides))
    assert loaded["evaluation"]["anatomy"]["blend_weight"] == 0.2
    assert loaded["evaluation"]["anatomy"]["penalties"] == defaults["evaluation"]["anatomy"]["penalties"]
    loaded["models"]["clip_model_name"] = "changed"
    assert config.DEFAULT_CONFIG == defaults
    assert config.load_config() is cached


def test_word_matches_do_not_confuse_car_with_carpet(monkeypatch):
    monkeypatch.setattr(metrics, "get_spacy_nlp", lambda: lambda _: SimpleNamespace(vector_norm=0))
    assert not metrics.is_similar_object("car", "carpet", generic_words=[])
    assert not metrics.is_similar_object("", "car", generic_words=[])
    assert metrics.is_similar_object("car", "sports car", generic_words=[])


def test_missing_anatomy_does_not_improve_human_score(monkeypatch):
    monkeypatch.setattr(evaluator, "parse_prompt", lambda _: {"objects": ["hand"], "attributes": []})
    monkeypatch.setattr(evaluator, "generate_caption", lambda _: "a photograph of a hand")
    monkeypatch.setattr(evaluator, "get_captioning_warning", lambda: "")
    monkeypatch.setattr(evaluator, "semantic_object_match", lambda *a, **k: ([], ["hand"], ["object"]))
    monkeypatch.setattr(evaluator, "clip_similarities", lambda prompts, _: dict.fromkeys(prompts, 0.3))
    monkeypatch.setattr(evaluator, "detect_human_anomalies", lambda _: {
        "mediapipe_available": False, "anomaly_score": 0.0, "details": ["Unavailable"],
    })
    result = evaluator.evaluate_sample("a human hand", Image.new("RGB", (4, 4)))
    assert result["hallucination_score"] == result["base_hallucination_score"]
    assert result["unverified"] == ["hand"]
    assert result["missing"] == []
    assert result["review_required"] is True
    assert any("MediaPipe is unavailable" in message for message in result["warnings"])


def test_closed_hands_and_group_photos_are_not_anomalies(monkeypatch):
    hand = SimpleNamespace(landmark=[SimpleNamespace(x=0.0, y=0.0) for _ in range(21)])
    hands = SimpleNamespace(process=lambda _: SimpleNamespace(multi_hand_landmarks=[hand]))
    pose = SimpleNamespace(process=lambda _: SimpleNamespace(pose_landmarks=None))
    faces = SimpleNamespace(process=lambda _: SimpleNamespace(multi_face_landmarks=[object()] * 3))
    monkeypatch.setattr(anatomy, "get_mediapipe_models", lambda: (hands, pose, faces, True))
    result = anatomy.detect_human_anomalies(Image.new("RGB", (4, 4)))
    assert not result["missing_fingers"]
    assert not result["face_anomaly"]
    assert result["anomaly_score"] == 0.0


def test_unavailable_fcd_is_not_reported_as_perfect_zero(tmp_path, monkeypatch):
    def unexpected_embeddings(*args):
        pytest.fail("Missing baseline should skip inference")

    monkeypatch.setattr(realism, "compute_image_embeddings", unexpected_embeddings)
    assert realism.compute_fcd_for_generated([], str(tmp_path / "missing.npz")) is None
    assert realism.compute_fcd_for_generated(["a", "b"], str(tmp_path / "missing.npz")) is None


def test_fcd_still_reports_zero_for_identical_valid_distributions(tmp_path, monkeypatch):
    embeddings = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
    mean, covariance = realism.compute_stats(embeddings)
    baseline = tmp_path / "baseline.npz"
    np.savez(baseline, mu=mean, sigma=covariance)
    monkeypatch.setattr(realism, "compute_image_embeddings", lambda _: embeddings)
    assert realism.compute_fcd_for_generated(["a", "b", "c"], str(baseline)) == pytest.approx(0.0)


@pytest.mark.parametrize("embeddings", [np.empty((0, 2)), np.ones((1, 2)), np.array([[np.nan], [1.0]])])
def test_distribution_statistics_reject_invalid_samples(embeddings):
    with pytest.raises(ValueError):
        realism.compute_stats(embeddings)


def test_empty_summary_has_dashboard_keys():
    summary = compute_summary_statistics(pd.DataFrame())
    for key in ("clean_samples", "hallucinated_samples", "clean_rate_pct", "hallucinated_rate_pct"):
        assert summary[key] == 0


def test_failed_evaluations_do_not_change_summary_scores():
    summary = compute_summary_statistics(pd.DataFrame([
        {"adherence_score": 80.0, "hallucination_score": 90.0},
        {"adherence_score": 0.0, "hallucination_score": 0.0, "error": "Model failed"},
    ]))
    assert summary["total_samples"] == 1
    assert summary["avg_adherence"] == 80.0
    assert summary["clean_samples"] == 1
