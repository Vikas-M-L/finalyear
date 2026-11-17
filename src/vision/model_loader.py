import functools
import os
import torch
from typing import Tuple, Any, Optional

_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

_CLIP_MODEL = None
_CLIP_PREPROCESS = None
_CLIP_TOKENIZER = None

_BLIP_PROCESSOR = None
_BLIP_MODEL = None

_SPACY_NLP = None

_MEDIAPIPE_HANDS = None
_MEDIAPIPE_POSE = None
_MEDIAPIPE_FACE = None
_MEDIAPIPE_AVAILABLE = None


def get_device() -> str:
    """Returns 'cuda' if torch detects a GPU, else 'cpu'."""
    return _DEVICE


def get_clip_model(
    model_name: str = "ViT-B-32", pretrained: str = "openai"
) -> Tuple[Any, Any, Any, str]:
    """
    Lazily loads CLIP model, transform, and tokenizer on the active device.
    Supports open_clip or falls back to transformers.CLIPModel (e.g. openai/clip-vit-base-patch32).
    """
    global _CLIP_MODEL, _CLIP_PREPROCESS, _CLIP_TOKENIZER

    if _CLIP_MODEL is None:
        try:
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
        except (ImportError, Exception) as e:
            # Fallback to HuggingFace transformers CLIPModel
            from transformers import CLIPModel, CLIPProcessor

            hf_model_name = "openai/clip-vit-base-patch32"
            try:
                model = CLIPModel.from_pretrained(hf_model_name, local_files_only=True)
                processor = CLIPProcessor.from_pretrained(hf_model_name, local_files_only=True)
            except Exception:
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
    global _BLIP_PROCESSOR, _BLIP_MODEL

    if _BLIP_MODEL is None:
        from transformers import BlipProcessor, BlipForConditionalGeneration

        try:
            processor = BlipProcessor.from_pretrained(model_name, local_files_only=True)
            model = BlipForConditionalGeneration.from_pretrained(model_name, local_files_only=True)
        except Exception:
            try:
                # Attempt online download only if not forced offline
                processor = BlipProcessor.from_pretrained(model_name, timeout=5)
                model = BlipForConditionalGeneration.from_pretrained(model_name, timeout=5)
            except Exception as e:
                print(f"Warning: Could not load BLIP captioning model ({e}). Fallback mode active.")
                _BLIP_PROCESSOR = None
                _BLIP_MODEL = None
                return None, None, _DEVICE

        model = model.to(_DEVICE)
        model.eval()

        _BLIP_PROCESSOR = processor
        _BLIP_MODEL = model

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
            import subprocess

            subprocess.run(["python", "-m", "spacy", "download", model_name], check=True)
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
