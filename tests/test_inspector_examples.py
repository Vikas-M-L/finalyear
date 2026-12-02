from PIL import Image

from src.inspector_examples import INSPECTOR_EXAMPLES, get_inspector_examples


def test_bundled_examples_are_readable_and_have_prompts():
    assert len(get_inspector_examples()) == len(INSPECTOR_EXAMPLES) == 6
    assert len({example.id for example in INSPECTOR_EXAMPLES}) == 6
    for example in INSPECTOR_EXAMPLES:
        assert example.title.strip()
        assert example.prompt.strip()
        assert example.image_path.name.startswith("ai_")
        with Image.open(example.image_path) as image:
            image.verify()


def test_missing_example_image_is_skipped(monkeypatch, tmp_path):
    from dataclasses import replace
    from src import inspector_examples

    missing = replace(INSPECTOR_EXAMPLES[0], image_path=tmp_path / "missing.jpg")
    monkeypatch.setattr(inspector_examples, "INSPECTOR_EXAMPLES", (missing, INSPECTOR_EXAMPLES[1]))
    assert get_inspector_examples() == (INSPECTOR_EXAMPLES[1],)
