"""A-side byte/inventory and sample-loading checks, without extracting private data."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import sys
import zipfile

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from alpr.data.charset import canonical_bytes, charset_record
from alpr.data.preprocessing import crop_rgb, pixel_sha256, preprocess_crop


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def members(archive):
    result = {}
    for item in archive.infolist():
        if item.is_dir():
            continue
        name = PurePosixPath(item.filename)
        raw_name = item.orig_filename
        if name.is_absolute() or ".." in name.parts or "\\" in raw_name or ":" in raw_name:
            raise ValueError("Unsafe archive member path")
        if item.filename in result:
            raise ValueError("Duplicate archive member")
        result[item.filename] = item
    return result


def read_json(archive, name):
    return json.loads(archive.read(name).decode("utf-8"))


def jsonl(archive, name):
    return [json.loads(line) for line in archive.read(name).decode("utf-8").splitlines() if line.strip()]


def verify_delivery(train_zip, test_zip, evidence_zip, smoke_per_split=10):
    paths = {"train-dev": Path(train_zip), "test-private": Path(test_zip)}
    evidence_zip = Path(evidence_zip)
    with zipfile.ZipFile(evidence_zip) as evidence:
        members(evidence)
        packages = read_json(evidence, "packages.json")
        manifest_bytes = evidence.read("data-manifest.json")
        manifest = json.loads(manifest_bytes)
        split_bytes = evidence.read("split-manifest.json")
        split = json.loads(split_bytes)
        handoff = read_json(evidence, "handoff-status.json")
        if hashlib.sha256(manifest_bytes).hexdigest() != handoff["automated"]["data_manifest_sha256"]:
            raise ValueError("Data manifest differs from the handoff evidence")
        if hashlib.sha256(split_bytes).hexdigest() != manifest["split_manifest_sha256"]:
            raise ValueError("Split manifest checksum mismatch")
        if hashlib.sha256(canonical_bytes(split["members"])).hexdigest() != split["membership_sha256"]:
            raise ValueError("Frozen membership checksum mismatch")
        recovery = read_json(evidence, "qa-recovery.json") if "qa-recovery.json" in evidence.namelist() else None
    measured = {}
    for role, path in paths.items():
        measured[role] = {"filename": path.name, "sha256": sha256_file(path), "size_bytes": path.stat().st_size}
        if any(measured[role][key] != packages[role][key] for key in ("sha256", "size_bytes")):
            raise ValueError(f"Package checksum/size mismatch: {role}")
    with zipfile.ZipFile(paths["train-dev"]) as public, zipfile.ZipFile(paths["test-private"]) as private:
        archives = {"train-dev": public, "test-private": private}
        inventories = {key: members(value) for key, value in archives.items()}
        for i, item in enumerate(manifest["inventory"], 1):
            role, separator, relative = item["path"].partition("/")
            if not separator or role not in archives or relative not in inventories[role]:
                raise ValueError(f"Missing inventory artifact: {item['path']}")
            if inventories[role][relative].file_size != item["size_bytes"]:
                raise ValueError(f"Artifact size mismatch: {item['path']}")
            digest = hashlib.sha256()
            with archives[role].open(relative) as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(block)
            if digest.hexdigest() != item["sha256"]:
                raise ValueError(f"Artifact checksum mismatch: {item['path']}")
            if i % 2000 == 0:
                print(f"A-side inventory verification: {i}/{len(manifest['inventory'])}", flush=True)
        if any(name.startswith(("images/test/", "labels/test/", "annotations/test-")) for name in inventories["train-dev"]):
            raise ValueError("Test data leaked into train/dev package")
        metadata = read_json(public, "bundle-metadata.json")
        if metadata["split_manifest_sha256"] != hashlib.sha256(split_bytes).hexdigest():
            raise ValueError("Public bundle pins a different split")
        charset_bytes = public.read("charset.json")
        if (hashlib.sha256(charset_bytes).hexdigest() != manifest["charset_sha256"]
                or json.loads(charset_bytes) != charset_record()):
            raise ValueError("Charset checksum/vocabulary mismatch")
        consumer = read_json(public, "consumer-code-manifest.json")
        for item in consumer["files"]:
            content = public.read(item["path"])
            if hashlib.sha256(content).hexdigest() != item["sha256"]:
                raise ValueError("Consumer code checksum mismatch")
            relative = PurePosixPath(item["path"]).relative_to("consumer-code")
            local = (ROOT / str(relative)).read_text(encoding="utf-8").encode("utf-8")
            if local != content:
                raise ValueError("Local shared code differs from the delivered consumer code")
        counts, smoke = {}, {}
        texts, images, groups = {}, {}, {}
        for name in ("train", "dev", "test"):
            archive = private if name == "test" else public
            rows = jsonl(archive, f"annotations/{name}-samples.jsonl")
            ids = [row["sample_id"] for row in rows]
            if len(set(ids)) != len(ids) or sorted(ids) != split["members"][name]:
                raise ValueError("Sample IDs differ from the frozen split")
            if len(rows) != manifest["counts"][name] or len(rows) != split["counts"][name]:
                raise ValueError("Split count mismatch")
            counts[name] = len(rows)
            texts[name] = {row["annotation"]["plate_text_nfc"] for row in rows}
            images[name] = {row["image_sha256"] for row in rows}
            groups[name] = {row["dedup_group_id"] for row in rows}
            if name == "test":
                continue
            crops = {row["sample_id"]: row for row in jsonl(public, f"annotations/{name}-crops.jsonl")}
            if set(crops) != set(ids):
                raise ValueError("GT crop coverage mismatch")
            tensors = []
            for row in rows[:smoke_per_split]:
                pixels = np.asarray(Image.open(io.BytesIO(public.read(row["runtime_image_path"]))).convert("RGB"))
                if pixel_sha256(pixels) != row["pixel_sha256"]:
                    raise ValueError("Image pixel checksum mismatch")
                values = public.read(f"labels/{name}/{row['sample_id']}.txt").decode().split()
                x1, y1, x2, y2 = row["annotation"]["bbox_xyxy"]
                expected = [(x1+x2)/2/row["width_px"], (y1+y2)/2/row["height_px"],
                            (x2-x1)/row["width_px"], (y2-y1)/row["height_px"]]
                if len(values) != 5 or values[0] != "0" or not np.allclose([float(v) for v in values[1:]], expected, atol=1e-9, rtol=0):
                    raise ValueError("YOLO label differs from the image annotation")
                crop = crops[row["sample_id"]]
                rgb_crop = np.asarray(Image.open(io.BytesIO(public.read(crop["path"]))).convert("RGB"))
                if not np.array_equal(rgb_crop, crop_rgb(pixels, row["annotation"]["bbox_xyxy"])):
                    raise ValueError("GT crop differs from the image rectangle")
                tensors.append(preprocess_crop(rgb_crop))
            batch = np.stack(tensors)
            if batch.shape != (len(tensors), 1, 32, 160) or not np.isfinite(batch).all():
                raise ValueError("OCR sample batch is invalid")
            smoke[name] = {"image_N": len(tensors), "yolo_labels_match": True,
                           "ocr_numpy_batch_shape": list(batch.shape)}
        for left, right in [("train", "dev"), ("train", "test"), ("dev", "test")]:
            if any(values[left] & values[right] for values in (texts, images, groups)):
                raise ValueError("Cross-split text/image/group overlap")
    return {
        "checked_at": datetime.now(timezone.utc).isoformat(), "status": "PASS",
        "verification_scope": "A-side package bytes, all listed artifacts, frozen splits and sample loading; no model training or recipient account test.",
        "packages": measured, "evidence_zip_sha256": sha256_file(evidence_zip),
        "data_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "split_manifest_sha256": hashlib.sha256(split_bytes).hexdigest(),
        "charset_sha256": hashlib.sha256(charset_bytes).hexdigest(),
        "code_snapshot": metadata["code_snapshot"], "inventory_verified_N": len(manifest["inventory"]),
        "counts": counts, "leakage_checks": "PASS: plate_text, image bytes, dedup groups",
        "sample_loading": smoke, "source_archive_bytes_reverified": False,
        "qa_recovery_method": recovery.get("recovery_version") if recovery else None,
        "new_visual_QA_performed": False, "recipient_confirmed": False,
        "G1": "CHƯA ĐẠT", "remaining": ["Pin prepared Kaggle dataset URLs/versions", "Recipient access and sample-loading confirmation"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-zip", type=Path, required=True)
    parser.add_argument("--test-zip", type=Path, required=True)
    parser.add_argument("--evidence-zip", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = verify_delivery(args.train_zip, args.test_zip, args.evidence_zip)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(canonical_bytes(result))
    print(json.dumps(result, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
