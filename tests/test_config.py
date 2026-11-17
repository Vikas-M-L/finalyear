import os
import pytest
from src.config import load_config, resolve_image_path


def test_load_config():
    cfg = load_config()
    assert "models" in cfg
    assert "evaluation" in cfg
    assert "paths" in cfg
    assert cfg["models"]["clip_model_name"] == "ViT-B-32"


def test_resolve_image_path():
    resolved = resolve_image_path("data/finger_test/img1.jpeg")
    assert os.path.exists(resolved)
