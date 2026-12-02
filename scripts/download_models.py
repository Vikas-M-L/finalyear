"""Explicitly download the models once, outside interactive evaluation."""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config


def main():
    from transformers import (
        BlipForConditionalGeneration, BlipProcessor, CLIPModel, CLIPProcessor,
    )
    import spacy

    cfg = load_config().get("models", {})
    clip_name = "openai/clip-vit-base-patch32"
    blip_name = cfg.get("blip_model_name", "Salesforce/blip-image-captioning-base")
    print("Installing CLIP weights...", flush=True)
    CLIPProcessor.from_pretrained(clip_name)
    CLIPModel.from_pretrained(clip_name)
    print("Installing BLIP weights (this can take several minutes)...", flush=True)
    BlipProcessor.from_pretrained(blip_name)
    BlipForConditionalGeneration.from_pretrained(blip_name)
    spacy_name = cfg.get("spacy_model_name", "en_core_web_sm")
    try:
        spacy.load(spacy_name)
    except OSError:
        subprocess.run([sys.executable, "-m", "spacy", "download", spacy_name], check=True)
    print("Model setup complete. Restart the dashboard.", flush=True)


if __name__ == "__main__":
    main()
