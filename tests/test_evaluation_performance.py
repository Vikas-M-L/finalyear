"""Regression checks for shared inference and unchanged scoring behavior."""
from types import SimpleNamespace
import sys

import numpy as np
import pytest
import torch
from PIL import Image

from src.evaluation import evaluator
from src.vision import clip_utils, model_loader


class Inputs(dict):
    def to(self, device):
        return self


@pytest.mark.parametrize("backend", ["open_clip", "transformers_clip", "transformers_pooled"])
def test_many_prompts_encode_image_once(monkeypatch, backend):
    vectors = {"red": [1.0, 2.0], "blue": [-2.0, 1.0], "green": [3.0, 4.0]}
    image_calls = []
    text_calls = []

    def image_features(*args, **kwargs):
        image_calls.append(1)
        return torch.tensor([[2.0, 1.0]])

    def tokenize(prompts):
        text_calls.append(list(prompts))
        return torch.tensor([vectors[p] for p in prompts])

    if backend == "open_clip":
        model = SimpleNamespace(encode_image=image_features, encode_text=lambda x: x)
        preprocess = lambda image: torch.zeros(3, 2, 2)
        tokenizer = tokenize
    else:
        def feature_output(value):
            return SimpleNamespace(pooler_output=value) if backend == "transformers_pooled" else value

        model = SimpleNamespace(
            get_image_features=lambda **kwargs: feature_output(image_features(**kwargs)),
            get_text_features=lambda input_ids: feature_output(input_ids),
            config=SimpleNamespace(text_config=SimpleNamespace(max_position_embeddings=77)),
        )

        def preprocess(**kwargs):
            if "images" in kwargs:
                return Inputs(pixel_values=torch.zeros(1, 3, 2, 2))
            assert kwargs["truncation"] is True
            return Inputs(input_ids=tokenize(kwargs["text"]))

        tokenizer = "transformers_clip"

    monkeypatch.setattr(clip_utils, "get_clip_model", lambda: (model, preprocess, tokenizer, "cpu"))
    scores = clip_utils.clip_similarities(
        ["red", "blue", "red", "green"], Image.new("RGB", (2, 2)), batch_size=2
    )
    assert len(image_calls) == 1
    assert text_calls == [["red", "blue"], ["green"]]
    for prompt, vector in vectors.items():
        expected = np.dot([2, 1], vector) / (np.linalg.norm([2, 1]) * np.linalg.norm(vector))
        assert scores[prompt] == pytest.approx(expected, abs=1e-6)


def test_unreadable_image_skips_model_loading(monkeypatch, tmp_path):
    def unexpected_load():
        pytest.fail("Missing image should not load model weights")

    monkeypatch.setattr(clip_utils, "get_clip_model", unexpected_load)
    assert clip_utils.clip_similarities(["red"], str(tmp_path / "absent.png")) == {"red": 0.0}
    assert clip_utils.clip_similarities([], Image.new("RGB", (2, 2))) == {}


@pytest.mark.parametrize("include_anatomy", [True, False])
def test_evaluation_shares_image_and_preserves_penalties(monkeypatch, tmp_path, include_anatomy):
    path = tmp_path / "image.png"
    Image.new("RGB", (4, 4)).save(path)
    images = []
    stages = []
    open_image = Image.open
    opened = []

    def track_open(*args, **kwargs):
        opened.append(args[0])
        return open_image(*args, **kwargs)

    def caption(image):
        images.append(image)
        return "a red car near a tree"

    def similarities(prompts, image):
        images.append(image)
        scores = dict.fromkeys(prompts, 0.2)
        scores.update({
            "a red car": 0.4, "a blue car": 0.46,
            "a red tree": 0.4, "a blue tree": 0.45,
            evaluator.REALISTIC_PROMPT: 0.3, evaluator.UNREALISTIC_PROMPT: 0.1,
        })
        return scores

    def anatomy(image):
        images.append(image)
        return {"anomaly_score": 0.5, "details": ["test anomaly"]}

    monkeypatch.setattr(Image, "open", track_open)
    monkeypatch.setattr(evaluator, "parse_prompt", lambda _: {"objects": ["car", "tree"], "attributes": ["red"]})
    monkeypatch.setattr(evaluator, "generate_caption", caption)
    monkeypatch.setattr(evaluator, "semantic_object_match", lambda *a, **k: (["car", "tree"], [], []))
    monkeypatch.setattr(evaluator, "clip_similarities", similarities)
    monkeypatch.setattr(evaluator, "detect_human_anomalies", anatomy)
    monkeypatch.setattr(evaluator, "get_captioning_warning", lambda: "")

    result = evaluator.evaluate_sample(
        "a red car near a tree", str(path), include_anatomy, progress_callback=stages.append
    )
    assert len(opened) == 1
    assert len(images) == (3 if include_anatomy else 2)
    assert all(image is images[0] for image in images)
    assert result["color_mismatches"] == 1
    assert result["hallucination_status"] == "possible"
    assert len(result["hallucination_indicators"]) == (2 if include_anatomy else 1)
    assert result["base_hallucination_score"] == 80.0
    assert result["hallucination_score"] == (68.0 if include_anatomy else 80.0)
    assert result["realism_score"] == 100.0
    assert result["adherence_score"] == 76.0
    assert stages[0] == "Loading image"
    assert stages[-1] == "Finalizing scores"
    assert set(result["timings"]) == set(stages)
    assert all(seconds >= 0 for seconds in result["timings"].values())


@pytest.mark.parametrize("allow_downloads,attempts_per_load", [(False, 1), (True, 2)])
def test_failed_blip_load_has_retry_cooldown(monkeypatch, allow_downloads, attempts_per_load):
    attempts = []
    now = [100.0]

    def unavailable(*args, **kwargs):
        attempts.append(kwargs)
        raise OSError("Weights unavailable")

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        BlipProcessor=SimpleNamespace(from_pretrained=unavailable),
        BlipForConditionalGeneration=SimpleNamespace(from_pretrained=unavailable),
    ))
    monkeypatch.setattr(model_loader, "_BLIP_MODEL", None)
    monkeypatch.setattr(model_loader, "_BLIP_PROCESSOR", None)
    monkeypatch.setattr(model_loader, "_BLIP_RETRY_AFTER", 0.0)
    monkeypatch.setattr(model_loader, "_BLIP_ERROR", "")
    monkeypatch.setattr(model_loader, "load_config", lambda: {"models": {"allow_downloads": allow_downloads}})
    monkeypatch.setattr(model_loader, "_has_local_blip_weights", lambda name: True)
    monkeypatch.setattr(model_loader, "time", SimpleNamespace(monotonic=lambda: now[0]))
    assert model_loader.get_blip_model()[:2] == (None, None)
    assert len(attempts) == attempts_per_load
    assert model_loader.get_captioning_warning()
    assert model_loader.get_blip_model()[:2] == (None, None)
    assert len(attempts) == attempts_per_load
    now[0] += 61.0
    assert model_loader.get_blip_model()[:2] == (None, None)
    assert len(attempts) == attempts_per_load * 2
    if not allow_downloads:
        assert all(attempt.get("local_files_only") is True for attempt in attempts)


def test_missing_clip_weights_never_start_download(monkeypatch):
    attempts = []

    def unavailable(*args, **kwargs):
        attempts.append(kwargs)
        raise OSError("No cached weights")

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        CLIPModel=SimpleNamespace(from_pretrained=unavailable),
        CLIPProcessor=SimpleNamespace(from_pretrained=unavailable),
    ))
    monkeypatch.setitem(sys.modules, "open_clip", SimpleNamespace(
        create_model_and_transforms=lambda *a, **kw: pytest.fail("OpenCLIP must not download weights"),
    ))
    monkeypatch.setattr(model_loader, "_CLIP_MODEL", None)
    monkeypatch.setattr(model_loader, "load_config", lambda: {"models": {"allow_downloads": False}})
    with pytest.raises(RuntimeError, match="download_models.py"):
        model_loader.get_clip_model()
    assert attempts == [{"local_files_only": True}]


def test_missing_blip_skips_generation_imports(monkeypatch):
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace())
    monkeypatch.setattr(model_loader, "_BLIP_MODEL", None)
    monkeypatch.setattr(model_loader, "_BLIP_RETRY_AFTER", 0.0)
    monkeypatch.setattr(model_loader, "_BLIP_ERROR", "")
    monkeypatch.setattr(model_loader, "load_config", lambda: {"models": {"allow_downloads": False}})
    monkeypatch.setattr(model_loader, "_has_local_blip_weights", lambda name: False)
    assert model_loader.get_blip_model()[:2] == (None, None)
    assert "fallback caption" in model_loader.get_captioning_warning()


def test_missing_spacy_model_never_starts_download(monkeypatch):
    def unavailable(*args, **kwargs):
        raise OSError("No language model")

    monkeypatch.setitem(sys.modules, "spacy", SimpleNamespace(load=unavailable))
    monkeypatch.setattr(model_loader, "_SPACY_NLP", None)
    monkeypatch.setattr(model_loader, "load_config", lambda: {"models": {"allow_downloads": False}})
    with pytest.raises(RuntimeError, match="download_models.py"):
        model_loader.get_spacy_nlp()
