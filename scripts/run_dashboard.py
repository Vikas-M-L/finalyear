"""Warm local models before making the dashboard available for requests."""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


def main():
    from src.vision.model_loader import (
        get_blip_model, get_captioning_warning, get_clip_model, get_mediapipe_models, get_spacy_nlp,
    )

    print("Loading local CLIP model...", flush=True)
    get_clip_model()
    print("Loading local language model...", flush=True)
    get_spacy_nlp()
    print("Checking local captioning model...", flush=True)
    get_blip_model()
    if get_captioning_warning():
        print(get_captioning_warning(), flush=True)
    print("Initializing MediaPipe anatomy checks...", flush=True)
    if not get_mediapipe_models()[3]:
        print("MediaPipe is unavailable; optional anatomy checks will be skipped.", flush=True)
    print("Models initialized. Starting dashboard...", flush=True)
    from streamlit.web import cli

    cli.main(args=["run", str(PROJECT_ROOT / "app.py"), *sys.argv[1:]])


if __name__ == "__main__":
    main()
