"""Select reciprocal left/right photographs from the authors' pinned What'sUp release."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import json
from urllib.parse import quote
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

REPO = "amitakamath2/whatsup_vlms"
REV = "373b38706ec0f20a2506f61d6e7cae92aa89da31"


def fetch(directory):
    directory.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.mount(
        "https://",
        HTTPAdapter(
            max_retries=Retry(
                total=4, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504]
            )
        ),
    )
    result = session.get(
        f"https://huggingface.co/api/datasets/{REPO}/revision/{REV}", timeout=40
    )
    result.raise_for_status()
    files = {v["rfilename"] for v in result.json()["siblings"]}
    pairs = [
        s
        for s in files
        if s.startswith("controlled_images/")
        and "_left_of_" in s
        and s.replace("_left_of_", "_right_of_") in files
    ]
    pairs.sort(key=lambda s: sha256(("horizontal-v1|" + s).encode()).digest())
    selected = pairs[:48]
    assert len(selected) == 48

    def download(name):
        path = directory / Path(name).name
        if not path.exists():
            response = session.get(
                f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/{quote(name)}",
                timeout=90,
            )
            response.raise_for_status()
            path.write_bytes(response.content)
        return sha256(path.read_bytes()).hexdigest()

    items = []
    for left in selected:
        subject, landmark = Path(left).stem.split("_left_of_")
        for side, other in [("left", "right"), ("right", "left")]:
            key = left.replace("_left_of_", f"_{side}_of_")
            texts = [
                f"The {subject.replace('-', ' ')} is to the {direction} of the {landmark.replace('-', ' ')}."
                for direction in [side, other]
            ]
            items.append(
                dict(
                    pair=left,
                    source=key,
                    filename=Path(key).name,
                    side=side,
                    pos=texts[0],
                    neg=texts[1],
                )
            )
    with ThreadPoolExecutor(max_workers=6) as pool:
        for item, digest in zip(
            items, pool.map(download, [v["source"] for v in items])
        ):
            item["sha256"] = digest
    assert len({v["sha256"] for v in items}) == len(items)
    (directory / "pairs.json").write_text(json.dumps(items, indent=2), encoding="utf8")
    print("Downloaded and identified", len(items), "photographs.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    fetch(p.parse_args().directory)
