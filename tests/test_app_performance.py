from pathlib import Path
import shutil

import pandas as pd
import pytest

from src.evaluation import evaluator
from src.inspector_examples import INSPECTOR_EXAMPLES


def test_repeated_inspector_request_uses_cache_with_progress(monkeypatch):
    AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
    calls = []

    def evaluate(prompt, image, include_anatomy=True, progress_callback=None, include_grounding=False):
        calls.append(prompt)
        if progress_callback:
            progress_callback("Checking local models")
        result = {
            "prompt": prompt, "image_path": str(image), "caption": "a photograph of a hand",
            "clip_score": 0.3, "adherence_score": 70.0, "hallucination_score": 80.0,
            "base_hallucination_score": 80.0, "realism_score": 60.0, "final_score": 70.0,
            "matched": ["hand"], "missing": [], "extra": [], "color_mismatches": 0,
            "anatomy_anomaly_score": 0.0, "anatomy_details": "None detected",
            "precision": 1.0, "recall": 1.0, "warnings": ["Test caption warning"],
            "timings": {"Checking local models": 0.1},
        }
        if include_grounding:
            result["object_detections"] = [{"object": "hand", "confidence": 0.8, "box": [1, 1, 15, 15]}]
            result["object_evidence"] = {"hand": "object detector (tentative)"}
        return result

    monkeypatch.setattr(evaluator, "evaluate_sample", evaluate)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30).run()
    assert not app.exception
    app.sidebar.radio[0].set_value("🔍 Single Image Diagnostic Inspector").run()

    def click(label):
        next(button for button in app.button if button.label == label).click().run()
        assert not app.exception, [error.message for error in app.exception]

    click("Use Open palms")
    click("🚀 Analyze Image")
    assert len(app.get("download_button")) == 1
    app.run()
    assert not app.exception
    assert len(app.get("download_button")) == 1
    assert len(calls) == 1
    click("🚀 Analyze Image")
    assert len(calls) == 1
    assert next(metric for metric in app.metric if metric.label == "Assessment").value == "Incomplete"
    assert any(metric.label == "Possible hallucination indicators" for metric in app.metric)
    assert any(item.value == "Hallucination assessment" for item in app.subheader)
    assert any("Inconclusive" in item.value for item in app.warning)
    assert any(item.value == "Test caption warning" for item in app.warning)
    app.text_input[0].set_value("a different photograph of a hand").run()
    assert len(app.get("download_button")) == 0
    click("🚀 Analyze Image")
    assert len(calls) == 2
    next(box for box in app.sidebar.checkbox if box.label == "Object detection (OWL-ViT)").check().run()
    assert not app.exception
    assert len(app.get("download_button")) == 0
    click("🚀 Analyze Image")
    assert len(calls) == 3
    assert any(expander.label == "View object detection boxes" for expander in app.expander)
    assert len(app.dataframe) >= 1
    assert any("hand (detector: review)" in item.value for item in app.markdown)
    hostile_prompt = "<script>example</script>"
    app.text_input[0].set_value(hostile_prompt).run()
    click("🚀 Analyze Image")
    assert any("&lt;script&gt;example&lt;/script&gt;" in item.value for item in app.markdown)
    assert all(hostile_prompt not in item.value for item in app.markdown)


@pytest.mark.parametrize("workspace", ["single", "batch"])
def test_failed_analysis_never_shows_success_or_routes_images(monkeypatch, workspace):
    AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
    root = Path(__file__).resolve().parents[1]

    def fail(*args, **kwargs):
        raise RuntimeError("Test model load failed")

    monkeypatch.setattr(evaluator, "evaluate_sample", fail)
    monkeypatch.setattr(shutil, "copy", lambda *a, **k: pytest.fail("Failed analysis must not classify an image"))
    monkeypatch.setattr(pd, "read_csv", lambda *a, **k: pd.DataFrame([
        {"prompt": "a human hand", "image_path": str(root / "data/finger_test/img1.jpeg")},
    ]))
    app = AppTest.from_file(str(root / "app.py"), default_timeout=30).run()
    assert not app.exception

    def click(label):
        next(button for button in app.button if button.label == label).click().run()
        assert not app.exception, [error.message for error in app.exception]

    if workspace == "single":
        app.sidebar.radio[0].set_value("🔍 Single Image Diagnostic Inspector").run()
        click("Use Open palms")
        click("🚀 Analyze Image")
    else:
        app.session_state["fcd_score"] = 12.3
        next(box for box in app.checkbox if box.label == "Compute Fréchet CLIP Distance").uncheck().run()
        click("🚀 Start Evaluation")
        assert app.session_state["fcd_score"] is None
    assert any("Test model load failed" in item.value for item in app.error)
    assert not app.success


def test_successful_single_sample_batch_renders_entire_results_screen(monkeypatch):
    AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
    root = Path(__file__).resolve().parents[1]
    image_path = str(root / "data/finger_test/img1.jpeg")
    calls = []

    def evaluate(prompt, image, include_anatomy=True, progress_callback=None):
        calls.append(prompt)
        return {
            "prompt": prompt, "image_path": image_path, "caption": "a photograph of a hand",
            "clip_score": 0.3, "adherence_score": 70.0, "hallucination_score": 80.0,
            "base_hallucination_score": 80.0, "realism_score": 60.0, "final_score": 70.0,
            "matched": ["hand"], "missing": [], "extra": [], "color_mismatches": 0,
            "anatomy_anomaly_score": 0.0, "anatomy_details": "None detected",
            "precision": 1.0, "recall": 1.0, "warnings": [], "timings": {},
        }

    monkeypatch.setattr(evaluator, "evaluate_sample", evaluate)
    monkeypatch.setattr(shutil, "copy", lambda *a, **k: None)
    monkeypatch.setattr(pd, "read_csv", lambda *a, **k: pd.DataFrame([
        {"prompt": "a human hand", "image_path": image_path},
    ]))
    app = AppTest.from_file(str(root / "app.py"), default_timeout=30).run()
    assert not app.exception
    next(button for button in app.button if button.label == "🚀 Start Evaluation").click().run()
    assert not app.exception, [error.message for error in app.exception]
    assert len(app.get("plotly_chart")) == 5
    assert len(app.get("download_button")) == 1
    assert len(app.tabs) == 3
    next(slider for slider in app.slider if slider.label.startswith("Filter by Minimum Adherence")).set_value(50.0).run()
    assert not app.exception, [error.message for error in app.exception]
    assert len(app.get("plotly_chart")) == 5
    assert len(calls) == 1


def test_inspector_examples_load_matching_inputs_and_preserve_prompt_edits():
    AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
    root = Path(__file__).resolve().parents[1]
    app = AppTest.from_file(str(root / "app.py"), default_timeout=30).run()
    app.sidebar.radio[0].set_value("🔍 Single Image Diagnostic Inspector").run()
    assert not app.exception
    assert len([button for button in app.button if button.label.startswith("Use ")]) == 6
    assert len(app.get("imgs")) == 6

    for revision, example in enumerate(INSPECTOR_EXAMPLES, 1):
        next(button for button in app.button if button.label == f"Use {example.title}").click().run()
        assert not app.exception, [error.message for error in app.exception]
        assert app.text_input[0].value == example.prompt
        assert app.session_state["single_prompt"] == example.prompt
        assert app.session_state["single_image_path"] == str(example.image_path)
        assert app.session_state["single_upload_revision"] == revision
        assert len(app.get("imgs")) == 7  # Six thumbnails and the selected preview.
        assert any(button.label == "🚀 Analyze Image" for button in app.button)

    edited_prompt = "An edited prompt for the selected example"
    app.text_input[0].set_value(edited_prompt).run()
    app.sidebar.radio[0].set_value("📊 Dataset Analytics & Batch Run").run()
    app.sidebar.radio[0].set_value("🔍 Single Image Diagnostic Inspector").run()
    assert not app.exception
    assert app.text_input[0].value == edited_prompt
    assert app.session_state["single_image_path"] == str(INSPECTOR_EXAMPLES[-1].image_path)
