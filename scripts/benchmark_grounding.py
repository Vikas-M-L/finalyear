"""Measure object detections against a CSV of human-reviewed object labels."""
import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PIL import Image
from src.config import resolve_image_path
from src.vision.object_grounding import detect_requested_objects


def benchmark(path, detect=detect_requested_objects):
    groups = {}
    with open(path, newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames or not {"image_path", "object", "present"}.issubset(reader.fieldnames):
            raise ValueError("CSV must contain image_path, object, and present columns")
        for number, row in enumerate(reader, 2):
            image_path, obj, label = (row[key].strip() for key in ("image_path", "object", "present"))
            if not image_path or not obj or label not in {"0", "1"}:
                raise ValueError(f"Invalid label on row {number}: present must be 0 or 1")
            group = groups.setdefault(image_path, {})
            if obj in group:
                raise ValueError(f"Duplicate object label on row {number}")
            group[obj] = label == "1"
    if not groups:
        raise ValueError("The label CSV is empty")
    counts = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    records = []
    for image_path, labels in groups.items():
        if len(labels) > 20:
            raise ValueError(f"At most 20 objects per image are supported: {image_path}")
        with Image.open(resolve_image_path(image_path)) as source:
            image = source.convert("RGB")
        detections = {item["object"]: item["confidence"] for item in detect(image, list(labels))}
        for obj, present in labels.items():
            found = obj in detections
            key = "tp" if present and found else "fn" if present else "fp" if found else "tn"
            counts[key] += 1
            records.append({"image_path": image_path, "object": obj, "present": present,
                            "detected": found, "confidence": detections.get(obj), "result": key})
    precision_den = counts["tp"] + counts["fp"]
    recall_den = counts["tp"] + counts["fn"]
    metrics = {**counts, "precision": counts["tp"] / precision_den if precision_den else None,
               "recall": counts["tp"] / recall_den if recall_den else None,
               "images": len(groups), "labels": len(records)}
    return metrics, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", help="CSV with image_path, object, present (0 or 1)")
    parser.add_argument("--output", help="Optional CSV path for per-object predictions")
    parser.add_argument("--summary", help="Optional JSON path for metrics and run information")
    args = parser.parse_args()
    started = perf_counter()
    metrics, records = benchmark(args.labels)
    elapsed = perf_counter() - started
    print(json.dumps(metrics, indent=2))
    print(f"Elapsed time, including model loading: {elapsed:.2f}s")
    print("No detection at the threshold counts as a negative only for comparison with supplied labels.")
    if args.output:
        with open(args.output, "w", newline="", encoding="utf-8") as dest:
            writer = csv.DictWriter(dest, fieldnames=records[0].keys())
            writer.writeheader()
            writer.writerows(records)
    if args.summary:
        summary = {"dataset": str(args.labels), "model": "google/owlvit-base-patch32",
                   "threshold": 0.25, "run_utc": datetime.now(timezone.utc).isoformat(),
                   "elapsed_seconds": round(elapsed, 2), "metrics": metrics}
        with open(args.summary, "w", encoding="utf-8") as dest:
            json.dump(summary, dest, indent=2)


if __name__ == "__main__":
    main()
