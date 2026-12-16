"""Verify release allowlists and file hashes without opening evaluation gold or loading models."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath


def verify(root):
    root = Path(root).resolve()
    outer_path = root / "SHA256SUMS.json"
    if outer_path.is_file():
        outer = json.loads(outer_path.read_text(encoding="utf8"))
        for name, digest in outer.items():
            relative = PurePosixPath(name)
            if relative.is_absolute() or ".." in relative.parts or "\\" in name or ":" in name:
                raise ValueError("Invalid outer inventory path")
            path = root / relative
            if path.is_symlink() or not path.resolve().is_relative_to(root):
                raise ValueError("Outer inventory path escapes root")
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Outer inventory hash mismatch: {name}")
    manifest = json.loads((root / "release-manifest.json").read_text(encoding="utf8"))
    if manifest["status"] != "READY":
        raise ValueError("Release is not READY")
    seen = set()
    for scope, prefix in (("runtime_inventory", "runtime/"), ("evaluation_inventory", "evaluation/")):
        for row in manifest[scope]:
            relative = PurePosixPath(row["path"])
            if (relative.is_absolute() or ".." in relative.parts or "\\" in row["path"] or ":" in row["path"]
                    or not row["path"].startswith(prefix) or row["path"] in seen):
                raise ValueError("Invalid or duplicate scoped release path")
            seen.add(row["path"])
            path = root / relative
            if path.is_symlink() or not path.resolve().is_relative_to(root):
                raise ValueError("Release path escapes root")
            data = path.read_bytes()
            if len(data) != row["size_bytes"] or hashlib.sha256(data).hexdigest() != row["sha256"]:
                raise ValueError(f"Release hash mismatch: {relative}")
    for prefix in ("runtime", "evaluation"):
        actual = {p.relative_to(root).as_posix() for p in (root / prefix).rglob("*")
                  if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"}
        if actual != {p for p in seen if p.startswith(prefix + "/")}:
            raise ValueError(f"Unlisted or missing {prefix} files")
    run = root / "evaluation/test/run-manifest.json"
    if hashlib.sha256(run.read_bytes()).hexdigest() != manifest["frozen_run_manifest_sha256"]:
        raise ValueError("Frozen run manifest mismatch")
    return dict(status="VERIFIED", runtime_files=len(manifest["runtime_inventory"]),
                evaluation_files=len(manifest["evaluation_inventory"]), release_id=manifest["release_id"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    print(json.dumps(verify(parser.parse_args().release), indent=2))
