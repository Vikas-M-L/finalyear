import os
from copy import deepcopy
from typing import Any, Dict, Optional
import yaml

DEFAULT_CONFIG: Dict[str, Any] = {
    "models": {
        "allow_downloads": False,
        "blip_model_name": "Salesforce/blip-image-captioning-base",
        "clip_model_name": "ViT-B-32",
        "clip_pretrained": "openai",
        "spacy_model_name": "en_core_web_sm",
    },
    "evaluation": {
        "sim_threshold": 0.85,
        "clip_min_threshold": 0.20,
        "bad_caption_word_threshold": 4,
        "generic_words": ["photo", "image", "picture", "thing", "shot", "view"],
        "weights": {
            "adherence_weight": 0.33333,
            "hallucination_weight": 0.33333,
            "realism_weight": 0.33334,
        },
        "penalties": {
            "missing_object": 20,
            "extra_object": 12,
            "color_mismatch": 20,
            "structural_violation": 15,
            "bad_caption": 40,
            "low_clip": 30,
        },
        "anatomy": {
            "enabled": True,
            "blend_weight": 0.40,
            "penalties": {
                "extra_fingers": 0.40,
                "missing_fingers": 0.20,
                "extra_limbs": 0.30,
                "face_anomaly": 0.20,
            },
        },
    },
    "paths": {
        "dataset_csv": "data/dataset.csv",
        "real_stats_npz": "data/real_stats.npz",
        "fallback_data_dirs": [
            "data",
            "D:/halluncation/genai_hallucination_v2/data",
            "D:/hall_v3/data",
        ],
        "output_clean_dir": "outputs/clean_images",
        "output_hallucinated_dir": "outputs/hallucinated_images",
        "output_review_dir": "outputs/review_images",
        "output_reports_dir": "outputs/reports",
    },
}

_CONFIG_CACHE: Optional[Dict[str, Any]] = None


def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """Loads configuration from YAML file or returns default configuration."""
    global _CONFIG_CACHE
    use_default_path = config_path is None
    if _CONFIG_CACHE is not None and config_path is None:
        return _CONFIG_CACHE

    if config_path is None:
        candidate_paths = [
            os.path.join(os.getcwd(), "config", "settings.yaml"),
            os.path.join(os.path.dirname(os.path.dirname(__file__)), "config", "settings.yaml"),
            "config/settings.yaml",
        ]
        for candidate in candidate_paths:
            if os.path.exists(candidate):
                config_path = candidate
                break

    config = deepcopy(DEFAULT_CONFIG)
    if config_path and os.path.exists(config_path):
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                user_cfg = yaml.safe_load(f) or {}
                if not isinstance(user_cfg, dict):
                    raise ValueError("Configuration must contain a YAML mapping")
                _merge_config(config, user_cfg)
        except Exception as e:
            print(f"Warning: Failed to load config from {config_path}: {e}")

    if use_default_path:
        _CONFIG_CACHE = config
    return config


def _merge_config(config: Dict[str, Any], overrides: Dict[str, Any]) -> None:
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(config.get(key), dict):
            _merge_config(config[key], value)
        else:
            config[key] = deepcopy(value)


def resolve_image_path(image_path: str) -> str:
    """
    Intelligently resolves image path.
    1. Returns directly if file exists.
    2. Checks relative to current working directory.
    3. Checks against known fallback directories (e.g. data/, genai_hallucination_v2/data/).
    """
    if not image_path:
        return image_path

    # Clean separators
    norm_path = image_path.replace("\\", "/")

    # Direct check
    if os.path.exists(image_path):
        return os.path.abspath(image_path)
    if os.path.exists(norm_path):
        return os.path.abspath(norm_path)

    # Check relative to workspace
    cwd_path = os.path.join(os.getcwd(), norm_path)
    if os.path.exists(cwd_path):
        return os.path.abspath(cwd_path)

    # Search in fallback directories
    cfg = load_config()
    fallback_dirs = cfg.get("paths", {}).get("fallback_data_dirs", [])
    basename = os.path.basename(norm_path)

    for fallback in fallback_dirs:
        # Check direct subpath
        direct_candidate = os.path.join(fallback, norm_path)
        if os.path.exists(direct_candidate):
            return os.path.abspath(direct_candidate)

        # If path starts with 'data/', strip it and try
        if norm_path.startswith("data/"):
            sub_candidate = os.path.join(fallback, norm_path[5:])
            if os.path.exists(sub_candidate):
                return os.path.abspath(sub_candidate)

        # Check in images/ subfolder
        img_candidate = os.path.join(fallback, "images", basename)
        if os.path.exists(img_candidate):
            return os.path.abspath(img_candidate)

        # Check in finger_test/ subfolder
        finger_candidate = os.path.join(fallback, "finger_test", basename)
        if os.path.exists(finger_candidate):
            return os.path.abspath(finger_candidate)

        # Check in real_images/ subfolder
        real_candidate = os.path.join(fallback, "real_images", basename)
        if os.path.exists(real_candidate):
            return os.path.abspath(real_candidate)

    return image_path
