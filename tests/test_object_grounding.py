from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from src.evaluation import evaluator
from src.vision import object_grounding


def test_detector_returns_best_box_per_requested_object(monkeypatch):
    class Inputs(dict):
        def to(self, device):
            return self

    class Processor:
        image_processor = SimpleNamespace(post_process_object_detection=lambda **kwargs: [{
            "scores": torch.tensor([0.3, 0.8, 0.6]),
            "labels": torch.tensor([0, 0, 1]),
            "boxes": torch.tensor([[0, 0, 1, 1], [1, 2, 3, 4], [5, 6, 7, 8]]),
        }])

        def __call__(self, **kwargs):
            assert kwargs["text"] == [["a photo of a cat", "a photo of a sofa"]]
            return Inputs()

    monkeypatch.setattr(object_grounding, "_load_detector", lambda: (Processor(), lambda **kw: object()))
    monkeypatch.setattr(object_grounding, "get_device", lambda: "cpu")
    result = object_grounding.detect_requested_objects(Image.new("RGB", (10, 10)), ["cat", "sofa", "cat"])
    assert result == [
        {"object": "cat", "confidence": 0.8, "box": [1.0, 2.0, 3.0, 4.0]},
        {"object": "sofa", "confidence": 0.6, "box": [5.0, 6.0, 7.0, 8.0]},
    ]


def test_detection_overlay_does_not_change_original_image():
    image = Image.new("RGB", (20, 20), "black")
    annotated = object_grounding.draw_detections(image, [
        {"object": "cat", "confidence": 0.8, "box": [2, 2, 15, 15]},
    ])
    assert image.getpixel((2, 2)) == (0, 0, 0)
    assert annotated.getpixel((2, 2)) != (0, 0, 0)


def test_weak_candidates_require_explicit_opt_in(monkeypatch):
    class Inputs(dict):
        def to(self, device):
            return self

    class Processor:
        def __call__(self, **kwargs):
            return Inputs()

        @property
        def image_processor(self):
            def post_process_object_detection(**kwargs):
                scores = torch.tensor([0.27, 0.17, 0.05])
                keep = scores > kwargs["threshold"]
                return [{"scores": scores[keep], "labels": torch.tensor([0, 1, 2])[keep],
                         "boxes": torch.tensor([[1, 1, 4, 4], [5, 5, 8, 8], [0, 0, 2, 2]])[keep]}]
            return SimpleNamespace(post_process_object_detection=post_process_object_detection)

    monkeypatch.setattr(object_grounding, "_load_detector", lambda: (Processor(), lambda **kw: object()))
    monkeypatch.setattr(object_grounding, "get_device", lambda: "cpu")
    image = Image.new("RGB", (10, 10))
    objects = ["cat", "sofa", "car"]
    assert [d["object"] for d in object_grounding.detect_requested_objects(image, objects)] == ["cat"]
    candidates = object_grounding.detect_requested_objects(image, objects, include_weak=True)
    assert [(d["object"], d["confidence_level"]) for d in candidates] == [
        ("cat", "detection"), ("sofa", "review candidate")]
    annotated = object_grounding.draw_detections(image, [candidates[1]])
    assert annotated.getpixel((5, 5)) == (255, 176, 32)
    assert image.getpixel((5, 5)) == (0, 0, 0)


@pytest.mark.parametrize("detector_result,raises", [
    ([{"object": "pizza", "confidence": 0.7, "box": [1, 2, 3, 4]}], False),
    ([{"object": "pizza", "confidence": 0.17, "confidence_level": "review candidate", "box": [1, 2, 3, 4]}], False),
    ([], False),
    ([], True),
])
def test_detector_evidence_is_optional_and_never_proves_absence(monkeypatch, detector_result, raises):
    monkeypatch.setattr(evaluator, "generate_caption", lambda _: "a photograph of a kitchen")
    monkeypatch.setattr(evaluator, "get_captioning_warning", lambda: "")
    monkeypatch.setattr(evaluator, "clip_similarities", lambda prompts, _: dict.fromkeys(prompts, 0.3))

    def detect(image, objects, include_weak=False):
        assert "pizza" in objects
        assert include_weak is True
        if raises:
            raise OSError("weights unavailable")
        return detector_result

    monkeypatch.setattr(object_grounding, "detect_requested_objects", detect)
    result = evaluator.evaluate_sample("pizza in a kitchen", Image.new("RGB", (4, 4)),
                                       include_anatomy=False, include_grounding=True)
    assert result["missing"] == []
    assert result["review_required"] is True
    assert result["object_detection_status"] == ("unavailable" if raises else "complete")
    if detector_result and detector_result[0].get("confidence_level") != "review candidate":
        assert "pizza" in result["matched"]
        assert result["object_evidence"]["pizza"] == "object detector (tentative)"
        assert result["object_detections"] == detector_result
    else:
        assert "pizza" in result["unverified"]
        assert "pizza" not in result["matched"]
        assert "pizza" not in result["object_evidence"]
        if detector_result:
            assert any("review candidates" in warning for warning in result["warnings"])
    if raises:
        assert any("Object detection was unavailable" in warning for warning in result["warnings"])


def test_benchmark_counts_labeled_positive_and_negative_cases(tmp_path):
    from scripts.benchmark_grounding import benchmark

    for name in ("one.png", "two.png"):
        Image.new("RGB", (4, 4)).save(tmp_path / name)
    labels = tmp_path / "labels.csv"
    labels.write_text(
        f"image_path,object,present\n{tmp_path / 'one.png'},cat,1\n{tmp_path / 'one.png'},dog,0\n"
        f"{tmp_path / 'two.png'},pizza,1\n{tmp_path / 'two.png'},bus,0\n", encoding="utf-8"
    )

    def detect(image, objects):
        name = "cat" if "cat" in objects else "bus"
        return [{"object": name, "confidence": 0.8}]

    metrics, records = benchmark(labels, detect)
    assert metrics == {"tp": 1, "fp": 1, "fn": 1, "tn": 1,
                       "precision": 0.5, "recall": 0.5, "images": 2, "labels": 4}
    assert {row["result"] for row in records} == {"tp", "fp", "fn", "tn"}


def test_benchmark_rejects_invalid_labels(tmp_path):
    from scripts.benchmark_grounding import benchmark
    labels = tmp_path / "labels.csv"
    labels.write_text("image_path,object,present\nimage.png,cat,maybe\n", encoding="utf-8")
    with pytest.raises(ValueError, match="0 or 1"):
        benchmark(labels)
