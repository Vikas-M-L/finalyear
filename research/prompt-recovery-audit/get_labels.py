"""Fetch the three public label files at the pinned SugarCrepe revision."""

from pathlib import Path
import argparse, hashlib, urllib.request

REV = "0047054b243992f0fad63d6f64f7544862daf846"
FILES = {
    "replace_obj": "9d299600639947e9d15281a9ded1382b376cf4ea088a8d08a1314bfe76e81898",
    "replace_att": "9fe55fd4c0a9ad1f85d486d9f6d0215b41f867eb025026e7f7b5ce44352545ee",
    "replace_rel": "356bcc2fc4c6aed3f4d9fd50acc58489bb1fe70c28791f9368d4cbf9ea39cdc9",
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    dest = p.parse_args().folder
    dest.mkdir(parents=True, exist_ok=True)
    for stem, expected in FILES.items():
        name = stem + ".json"
        path = dest / name
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == expected:
            continue
        with urllib.request.urlopen(
            "https://raw.githubusercontent.com/RAIVNLab/sugar-crepe/"
            + REV
            + "/data/"
            + name,
            timeout=60,
        ) as response:
            payload = response.read()
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError("Unexpected checksum for " + name)
        path.write_bytes(payload)


if __name__ == "__main__":
    main()
