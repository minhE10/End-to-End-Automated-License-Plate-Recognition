"""Extract the hash-verified dev subset from the Version 1 Kaggle archive."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile


def main():
    repo = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=repo / "data/raw/alpr-train-dev-v1-kaggle.zip")
    parser.add_argument("--output", type=Path, default=repo / "data/raw/alpr-dev-v1")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    sha = lambda data: hashlib.sha256(data).hexdigest()
    manifest = json.loads((repo / "manifests/data-v1/data-manifest.json").read_text(encoding="utf8"))
    wanted = {row["path"].removeprefix("train-dev/"): row for row in manifest["inventory"]
              if row["path"].startswith(("train-dev/images/dev/", "train-dev/crops/dev/", "train-dev/labels/dev/",
                                         "train-dev/annotations/dev-", "train-dev/charset.json"))}
    with zipfile.ZipFile(args.archive) as archive:
        if len(archive.namelist()) != len(set(archive.namelist())):
            raise ValueError("Duplicate archive paths")
        for name, row in wanted.items():
            data = archive.read(name)
            if sha(data) != row["sha256"] or len(data) != row["size_bytes"]:
                raise ValueError(f"Hash mismatch: {name}")
        split = archive.read("split-manifest.json")
        if sha(split) != manifest["split_manifest_sha256"]:
            raise ValueError("Split manifest mismatch")
        args.output.mkdir(parents=True, exist_ok=False)
        for name in list(wanted) + ["split-manifest.json"]:
            target = args.output / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(name))
    print(f"Verified/extracted {len(wanted)} dev artifacts; no train or test images extracted")


if __name__ == "__main__":
    main()
