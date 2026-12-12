"""Replay the selected OCR checkpoint against the 500 Version 1 GT dev crops."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from alpr.data.loading import resolve_file
from alpr.evaluation.metrics import text_metrics
from alpr.interfaces import RuntimeCrop
from alpr.recognition.inference import PlateRecognizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    args = parser.parse_args()
    run = Path(__file__).resolve().parent / "runs/grayscale"
    model = PlateRecognizer(run / "best.pt", (run / "best.sha256").read_text().strip(),
                            "cuda" if torch.cuda.is_available() else "cpu")
    saved = {r["sample_id"]: r for r in json.loads((run / "best-dev.json").read_text(encoding="utf8"))}
    pairs = {}
    for line in (args.bundle / "annotations/dev-crops.jsonl").read_text(encoding="utf8").splitlines():
        row = json.loads(line)
        key = row["sample_id"]
        with Image.open(resolve_file(args.bundle, row["path"])) as im:
            crop = RuntimeCrop(row["crop_id"], key, np.asarray(im.convert("RGB")))
        prediction, = model.recognize([crop])
        pair = (prediction["text_nfc"], row["plate_text_nfc"])
        if key in pairs or pair != (saved[key]["prediction"], saved[key]["truth"]):
            raise ValueError(f"Dev record mismatch for {key}")
        pairs[key] = pair
    if pairs.keys() != saved.keys() or len(pairs) != 500:
        raise ValueError("Incomplete dev coverage")
    print(json.dumps(text_metrics(pairs.values()), indent=2))


if __name__ == "__main__":
    main()
