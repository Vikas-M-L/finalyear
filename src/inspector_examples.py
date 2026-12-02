"""Bundled image/prompt pairs for the single-image inspector."""
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple


@dataclass(frozen=True)
class InspectorExample:
    id: str
    title: str
    prompt: str
    image_path: Path


_EXAMPLE_DIR = Path(__file__).resolve().parents[1] / "data" / "examples"

INSPECTOR_EXAMPLES = (
    InspectorExample(
        "cats", "Cats on a sofa",
        "Two tabby cats resting on a bright pink sofa in a living room.",
        _EXAMPLE_DIR / "ai_cats_on_sofa.png",
    ),
    InspectorExample(
        "kitchen", "Pizza kitchen",
        "A chef in a white jacket preparing a pizza in a kitchen with pans hanging on the wall.",
        _EXAMPLE_DIR / "ai_pizza_kitchen.png",
    ),
    InspectorExample(
        "sidewalk", "City sidewalk",
        "A person walking on a city sidewalk beside a blue construction fence and a shopping cart.",
        _EXAMPLE_DIR / "ai_city_sidewalk.png",
    ),
    InspectorExample(
        "hydrant", "Red fire hydrant",
        "A red fire hydrant on a sidewalk outside a brick building, with a person in the background.",
        _EXAMPLE_DIR / "ai_fire_hydrant.png",
    ),
    InspectorExample(
        "anime", "Anime illustration",
        "An anime-style illustration of a woman with long dark hair wearing a red and white outfit in a stone alley.",
        _EXAMPLE_DIR / "ai_anime_alley.png",
    ),
    InspectorExample(
        "palms", "Open palms",
        "A person wearing glasses holding up both open hands toward the camera.",
        _EXAMPLE_DIR / "ai_open_palms.png",
    ),
)


def get_inspector_examples() -> Tuple[InspectorExample, ...]:
    """Return examples whose bundled images are present on this installation."""
    return tuple(example for example in INSPECTOR_EXAMPLES if example.image_path.is_file())
