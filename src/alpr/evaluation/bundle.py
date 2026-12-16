"""Verify the frozen Version 1 test bundle, including every image and label file."""

import hashlib
import json
import stat
import zipfile
from pathlib import Path, PurePosixPath


SPLIT_SHA256 = "64144acff07c9a4bd55fb54d4bb6542258314416b4e9789897a09c5ba5d1d91b"
DATA_MANIFEST_SHA256 = "25259a911376b898498615d9811826e7127c6e045941f86933a8f381adc640b2"
EXTRA_METADATA = {"bundle-metadata.json", "split-manifest.json", "test-source-metadata.json"}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def frozen_inventory(repo):
    data = (repo / "manifests/data-v1/data-manifest.json").read_bytes()
    if sha256(data) != DATA_MANIFEST_SHA256:
        raise ValueError("Repository data manifest differs from frozen Version 1")
    return {item["path"].removeprefix("test-private/"): item
            for item in json.loads(data)["inventory"] if item["path"].startswith("test-private/")}


def verify_contents(names, read, repo):
    inventory = frozen_inventory(repo)
    if set(names) != set(inventory) | EXTRA_METADATA:
        raise ValueError("Test bundle file inventory differs from Version 1")
    if sha256(read("split-manifest.json")) != SPLIT_SHA256:
        raise ValueError("Test split manifest differs from frozen Version 1")
    split = json.loads(read("split-manifest.json"))
    if split["counts"]["test"] != 500 or len(set(split["members"]["test"])) != 500:
        raise ValueError("Expected exactly 500 frozen test IDs")
    metadata = json.loads(read("bundle-metadata.json"))
    if metadata["data_version"] != "alpr-data-v1" or metadata["split_manifest_sha256"] != SPLIT_SHA256:
        raise ValueError("Unexpected bundle metadata")
    for name, item in inventory.items():
        data = read(name)
        if len(data) != item["size_bytes"] or sha256(data) != item["sha256"]:
            raise ValueError(f"Test artifact checksum mismatch: {name}")
    return dict(files=len(names), verified_inventory_files=len(inventory), images=500,
                split_manifest_sha256=SPLIT_SHA256, data_manifest_sha256=DATA_MANIFEST_SHA256)


def verify_test_bundle(bundle, repo):
    bundle = Path(bundle).resolve()
    names = []
    for path in bundle.rglob("*"):
        if path.is_symlink() or not path.resolve().is_relative_to(bundle):
            raise ValueError("Test bundle contains a link outside its directory")
        if path.is_file():
            names.append(path.relative_to(bundle).as_posix())
    return verify_contents(names, lambda name: (bundle / name).read_bytes(), repo)


def extract_test_bundle(archive, output, repo):
    output = Path(output).resolve()
    if output.exists():
        raise ValueError("Choose a new test bundle directory")
    with zipfile.ZipFile(archive) as zipped:
        names = [entry.filename for entry in zipped.infolist() if not entry.is_dir()]
        if len(names) != len(set(names)):
            raise ValueError("Duplicate ZIP paths")
        for entry in zipped.infolist():
            path = PurePosixPath(entry.filename)
            if (path.is_absolute() or ".." in path.parts or "\\" in entry.filename
                    or ":" in entry.filename or stat.S_ISLNK(entry.external_attr >> 16)
                    or not (output / entry.filename).resolve().is_relative_to(output)):
                raise ValueError("Unsafe ZIP path")
        verification = verify_contents(names, zipped.read, repo)
        output.mkdir(parents=True, exist_ok=False)
        for name in names:
            target = output / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(zipped.read(name))
    return verification
