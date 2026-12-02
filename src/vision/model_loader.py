import sys
import time
from pathlib import Path
import torch
from typing import Tuple, Any, Optional
from src.config import load_config

_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

_CLIP_MODEL = None
_CLIP_PREPROCESS = None
_CLIP_TOKENIZER = None

_BLIP_PROCESSOR = None
_BLIP_MODEL = None
_BLIP_RETRY_AFTER = 0.0
_BLIP_ERROR = ""
_BLIP_LOCAL_WARNING = (
    "BLIP captioning is unavailable locally. A fallback caption was used; "
    "object matching and the resulting scores may be unreliable. "
    "Run python scripts/download_models.py to install the model weights."
)

_SPACY_NLP = None

_MEDIAPIPE_HANDS = None
_MEDIAPIPE_POSE = None
_MEDIAPIPE_FACE = None
_MEDIAPIPE_AVAILABLE = None


def get_device() -> str:
    """Returns 'cuda' if torch detects a GPU, else 'cpu'."""
    return _DEVICE


def get_captioning_warning() -> str:
    """Explain when the caption used for scoring is a fallback."""
    return _BLIP_ERROR


def get_model_status():
    """Read current model state without loading or downloading anything."""
    return {
        "clip": "Loaded" if _CLIP_MODEL is not None else "Not loaded",
        "blip": "Loaded" if _BLIP_MODEL is not None else ("Unavailable" if _BLIP_ERROR else "Not loaded"),
        "spacy": "Loaded" if _SPACY_NLP is not None else "Not loaded",
        "mediapipe": "Loaded" if _MEDIAPIPE_AVAILABLE else ("Unavailable" if _MEDIAPIPE_AVAILABLE is False else "Not loaded"),
    }


def _has_local_blip_weights(model_name: str) -> bool:
    """Check cache metadata without importing the caption-generation stack."""
    filenames = (
        "model.safetensors", "pytorch_model.bin",
        "model.safetensors.index.json", "pytorch_model.bin.index.json",
    )
    if Path(model_name).is_dir():
        return any((Path(model_name) / name).is_file() for name in filenames)
    from huggingface_hub import try_to_load_from_cache

    return any(isinstance(try_to_load_from_cache(model_name, name), str) for name in filenames)


def get_clip_model(
    model_name: str = "ViT-B-32", pretrained: str = "openai"
) -> Tuple[Any, Any, Any, str]:
    """
    Lazily loads CLIP model, transform, and tokenizer on the active device.
    Supports open_clip or falls back to transformers.CLIPModel (e.g. openai/clip-vit-base-patch32).
    """
    global _CLIP_MODEL, _CLIP_PREPROCESS, _CLIP_TOKENIZER

    if _CLIP_MODEL is None:
        allow_downloads = load_config().get("models", {}).get("allow_downloads", False)
        try:
            if not allow_downloads:
                # OpenCLIP can fetch URL-based weights even in HF offline mode.
                # Use the equivalent cached Transformers model in local-only mode.
                raise ImportError("Using local Transformers CLIP weights")
            import open_clip

            model, _, preprocess = open_clip.create_model_and_transforms(
                model_name, pretrained=pretrained
            )
            model = model.to(_DEVICE)
            model.eval()
            tokenizer = open_clip.get_tokenizer(model_name)

            _CLIP_MODEL = model
            _CLIP_PREPROCESS = preprocess
            _CLIP_TOKENIZER = tokenizer
        except Exception:
            # Fallback to HuggingFace transformers CLIPModel
            from transformers import CLIPModel, CLIPProcessor

            hf_model_name = "openai/clip-vit-base-patch32"
            try:
                model = CLIPModel.from_pretrained(hf_model_name, local_files_only=True)
                processor = CLIPProcessor.from_pretrained(hf_model_name, local_files_only=True)
            except Exception as e:
                if not allow_downloads:
                    raise RuntimeError(
                        "CLIP weights are not available locally. Run python scripts/download_models.py first."
                    ) from e
                model = CLIPModel.from_pretrained(hf_model_name)
                processor = CLIPProcessor.from_pretrained(hf_model_name)

            model = model.to(_DEVICE)
            model.eval()

            _CLIP_MODEL = model
            _CLIP_PREPROCESS = processor
            _CLIP_TOKENIZER = "transformers_clip"

    return _CLIP_MODEL, _CLIP_PREPROCESS, _CLIP_TOKENIZER, _DEVICE


def get_blip_model(
    model_name: str = "Salesforce/blip-image-captioning-base",
) -> Tuple[Any, Any, str]:
    """
    Lazily loads BLIP processor and model on the active device.
    Gracefully handles offline or missing weights.
    """
    global _BLIP_PROCESSOR, _BLIP_MODEL, _BLIP_RETRY_AFTER, _BLIP_ERROR

    if _BLIP_MODEL is None:
        if time.monotonic() < _BLIP_RETRY_AFTER:
            return None, None, _DEVICE
        allow_downloads = load_config().get("models", {}).get("allow_downloads", False)
        if not allow_downloads and not _has_local_blip_weights(model_name):
            _BLIP_ERROR = _BLIP_LOCAL_WARNING
            _BLIP_RETRY_AFTER = time.monotonic() + 60.0
            return None, None, _DEVICE
        from transformers import BlipProcessor, BlipForConditionalGeneration

        try:
            processor = BlipProcessor.from_pretrained(model_name, local_files_only=True)
            model = BlipForConditionalGeneration.from_pretrained(model_name, local_files_only=True)
        except Exception:
            if not allow_downloads:
                _BLIP_ERROR = _BLIP_LOCAL_WARNING
                _BLIP_RETRY_AFTER = time.monotonic() + 60.0
                return None, None, _DEVICE
            try:
                processor = BlipProcessor.from_pretrained(model_name)
                model = BlipForConditionalGeneration.from_pretrained(model_name)
            except Exception as e:
                print(f"Warning: Could not load BLIP captioning model ({e}). Fallback mode active.")
                _BLIP_ERROR = "BLIP could not be loaded. A fallback caption was used; scores may be unreliable."
                _BLIP_PROCESSOR = None
                _BLIP_MODEL = None
                # Avoid repeating failed downloads for every image in a batch.
                _BLIP_RETRY_AFTER = time.monotonic() + 60.0
                return None, None, _DEVICE

        model = model.to(_DEVICE)
        model.eval()

        _BLIP_PROCESSOR = processor
        _BLIP_MODEL = model
        _BLIP_RETRY_AFTER = 0.0
        _BLIP_ERROR = ""

    return _BLIP_PROCESSOR, _BLIP_MODEL, _DEVICE


def get_spacy_nlp(model_name: str = "en_core_web_sm"):
    """
    Lazily loads spaCy language model.
    """
    global _SPACY_NLP

    if _SPACY_NLP is None:
        import spacy

        try:
            _SPACY_NLP = spacy.load(model_name)
        except OSError:
            if not load_config().get("models", {}).get("allow_downloads", False):
                raise RuntimeError(
                    f"spaCy model {model_name} is missing. Run python scripts/download_models.py first."
                )
            import subprocess

            subprocess.run([sys.executable, "-m", "spacy", "download", model_name], check=True)
            _SPACY_NLP = spacy.load(model_name)

    return _SPACY_NLP


def get_mediapipe_models():
    """
    Lazily initializes MediaPipe pose, hands, and face mesh detectors.
    Returns (hands, pose, face_mesh, available_bool).
    """
    global _MEDIAPIPE_HANDS, _MEDIAPIPE_POSE, _MEDIAPIPE_FACE, _MEDIAPIPE_AVAILABLE

    if _MEDIAPIPE_AVAILABLE is None:
        try:
            import mediapipe as mp

            mp_pose = mp.solutions.pose
            mp_hands = mp.solutions.hands
            mp_face = mp.solutions.face_mesh

            _MEDIAPIPE_POSE = mp_pose.Pose(
                static_image_mode=True, min_detection_confidence=0.5
            )
            _MEDIAPIPE_HANDS = mp_hands.Hands(
                static_image_mode=True, max_num_hands=4, min_detection_confidence=0.5
            )
            _MEDIAPIPE_FACE = mp_face.FaceMesh(
                static_image_mode=True, max_num_faces=4, min_detection_confidence=0.5
            )
            _MEDIAPIPE_AVAILABLE = True
        except Exception as e:
            print(f"Warning: MediaPipe is unavailable: {e}")
            _MEDIAPIPE_AVAILABLE = False

    return _MEDIAPIPE_HANDS, _MEDIAPIPE_POSE, _MEDIAPIPE_FACE, _MEDIAPIPE_AVAILABLE
