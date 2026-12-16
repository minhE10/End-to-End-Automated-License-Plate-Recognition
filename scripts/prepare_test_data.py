"""Import a Kaggle ZIP after verifying all frozen Version 1 test artifacts."""

import argparse
import json
import sys
from pathlib import Path


def main():
    repo = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo / "src"))
    from alpr.evaluation.bundle import extract_test_bundle, sha256

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=repo / "data/raw/alpr-test-v1")
    args = parser.parse_args()
    provenance_path = args.output.parent / (args.output.name + "-provenance.json")
    if provenance_path.exists():
        parser.error("Provenance already exists; choose a new output directory")
    verification = extract_test_bundle(args.archive, args.output, repo)
    provenance = dict(dataset="minh3m25/alpr-test", version=1, source="Kaggle authenticated browser download",
                      archive_sha256=sha256(args.archive.read_bytes()),
                      original_package_sha256="a6449d449294dde87245e1d541ef8464516ac879e1ade6b44c8a81a113589b67",
                      archive_note="Kaggle repackaged the ZIP; uncompressed artifacts checked against frozen Git inventory.",
                      verification=verification)
    provenance_path.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(provenance, indent=2))
    print("Bundle:", args.output.resolve())


if __name__ == "__main__":
    main()
