"""Evaluate only the small image collection committed to this repository."""
import argparse
import hashlib
import json
import csv
from pathlib import Path
from .config import TEST_DIR, CLASS_NAMES, MODELS_DIR, RESULTS_DIR
from .inference import load_classifier, read_image, classify

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=MODELS_DIR / "mobilenet.keras")
    args = parser.parse_args()
    model = load_classifier(args.model)
    rows = []
    for path in sorted(TEST_DIR.glob("*_test.jpg")):
        expected = path.stem.removesuffix("_test")
        if expected not in CLASS_NAMES:
            raise ValueError(f"Unexpected test label: {expected}")
        result = classify(model, read_image(path))
        top = result["top3"][0]
        rows.append({"image": path.name, "expected": expected, "predicted": top["label"],
                     "model_score": top["score"], "correct": expected == top["label"]})
        print(f"{expected:>8} -> {top['label']:<8} {top['score']:.2%}")
    if not rows:
        raise ValueError("No test images found.")
    correct = sum(r["correct"] for r in rows)
    metrics = {"scope": "repository sample images only; not an independent full test set",
               "model": args.model.name, "sha256": hashlib.sha256(args.model.read_bytes()).hexdigest(),
               "samples": len(rows), "correct": correct, "sample_accuracy": correct / len(rows),
               "missing_classes": sorted(set(CLASS_NAMES) - {r["expected"] for r in rows})}
    out = RESULTS_DIR / "mobilenet_sample"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()
