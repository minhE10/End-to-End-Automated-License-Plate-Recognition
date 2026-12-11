"""Reconstruct a lost QA file from this user's explicit confirmation and pinned run.

Run with the ORIGINAL notebook bootstrap. This does not inspect plate pixels or
recover the original keystrokes. Every reconstructed row records that distinction.
No Kaggle publishing, credential access, training or source extraction is performed.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import shutil
import zipfile


PRIOR_RUN = {
    "created_at": "2026-12-10T08:09:18.295352+00:00",
    "source_reference": "https://www.kaggle.com/datasets/binh234/ccpd2019",
    "source_version": "1",
    "counts": {"train": 5000, "dev": 500, "test": 500},
    "pending_manifest_sha256": "c1964caf669cc4d74c2675c6171a38cf2db9240f089509c4b80f0779a85cef38",
    "ready_manifest_sha256": "25259a911376b898498615d9811826e7127c6e045941f86933a8f381adc640b2",
    "qa": {"N": 100, "reviewed_pass": 100, "random_pass": 80,
           "difficult_pass": 20, "pass": True},
    "recipient": "Khôi",
    "recipient_confirmed": False,
    "provenance_reviewed": True,
    "packages": {
        "train-dev": {"sha256": "aeeb8be525bf3b2621f31092faf5c832dd14d6e16cef9c33caa28d6f5586a1dc",
                      "size_bytes": 613335964},
        "test-private": {"sha256": "a6449d449294dde87245e1d541ef8464516ac879e1ade6b44c8a81a113589b67",
                         "size_bytes": 38163016},
    },
    "user_confirmation": (
        "bạn có thể khôi phục lai các file đó không, vì kết quả của tôi giống hoàn toàn "
        "với parser và bbox đúng hết. khôi phục lại theo kết quả này"
    ),
}


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def check_identity(output, proof, snapshot):
    from alpr.data.prepare import file_sha256
    manifest = load_json(output / "data-manifest.json")
    digest = file_sha256(output / "data-manifest.json")
    if digest not in {proof["pending_manifest_sha256"], proof["ready_manifest_sha256"]}:
        raise ValueError("Dataset checksum differs from the user's prior run; recovery refused.")
    if {key: manifest["counts"][key] for key in proof["counts"]} != proof["counts"]:
        raise ValueError("Frozen dataset counts differ from the prior run.")
    reference = load_json(output / "source-reference.json")
    if (reference["source_reference"] != proof["source_reference"]
            or reference["source_version"] != proof["source_version"]):
        raise ValueError("Frozen source/version differs from the prior run.")
    if reference["measured_source_metadata"].get("producer_snapshot") != snapshot:
        raise ValueError("Code snapshot differs; use the ORIGINAL embedded bootstrap.")
    return digest


def frozen_qa_selection(output):
    """Reproduce the original seed-42 selection; never accept a substituted QA set."""
    from alpr.data.loading import read_samples
    candidates = read_samples(output / "train-dev", "train") + read_samples(output / "train-dev", "dev")
    random.Random(42).shuffle(candidates)
    ordinary = candidates[:80]
    ordinary_ids = {row["sample_id"] for row in ordinary}
    difficult = sorted(
        (row for row in candidates if row["sample_id"] not in ordinary_ids),
        key=lambda row: (
            (row["annotation"]["bbox_xyxy"][2] - row["annotation"]["bbox_xyxy"][0])
            * (row["annotation"]["bbox_xyxy"][3] - row["annotation"]["bbox_xyxy"][1])
            / (row["width_px"] * row["height_px"]), row["sample_id"]),
    )[:20]
    return [(row["sample_id"], group, row["annotation"]["plate_text_nfc"])
            for group, selected in [("random", ordinary), ("small_plate", difficult)]
            for row in selected]


def restore_saved_bundle(input_root, work_root, release, contract, snapshot, proof):
    """Restore only the release bundle, never the archive/pool or synthetic fixtures."""
    from alpr.data.delivery import verify_bundle
    from alpr.data.prepare import file_sha256
    from alpr.data.source_pool import atomic_json
    work_root.mkdir(parents=True, exist_ok=True)
    output = work_root / release
    if output.exists():
        check_identity(output, proof, snapshot)
        verify_bundle(output, contract)
        print("Reusing the matching writable release bundle.", flush=True)
        return output
    accepted = {proof["pending_manifest_sha256"], proof["ready_manifest_sha256"]}
    candidates = sorted(
        path.parent for path in input_root.rglob("data-manifest.json")
        if path.parent.name == release and file_sha256(path) in accepted
    )
    if not candidates:
        raise RuntimeError(
            "Attach the SAVED OUTPUT of minh3m25/ccpd-test using Add Input. "
            "The CCPD2019 archive alone is insufficient; no source scan will be started."
        )
    source = candidates[0]
    digest = check_identity(source, proof, snapshot)
    required = sum(path.stat().st_size for path in source.rglob("*") if path.is_file())
    if shutil.disk_usage(work_root).free < required * 2 + 1024**3:
        raise ValueError("Not enough space to restore and package; saved Input is untouched.")
    stage = work_root / (release + ".restore-partial")
    marker = work_root / (release + ".restore-source.json")
    identity = {"source": str(source), "manifest_sha256": digest}
    if stage.exists() and (not marker.is_file() or load_json(marker) != identity):
        raise ValueError("Existing restore staging directory has a different source; refusing to overwrite.")
    atomic_json(marker, identity)
    print("Restoring saved bundle:", source, flush=True)
    shutil.copytree(source, stage, dirs_exist_ok=True)
    check_identity(stage, proof, snapshot)
    verify_bundle(stage, contract)
    # Both sides of this directory move are checked against the owned workspace.
    if stage.resolve().parent != work_root.resolve() or output.resolve().parent != work_root.resolve():
        raise ValueError("Restore target escaped the working root.")
    stage.replace(output)
    return output


def recover_confirmed_qa(output, contract, snapshot, proof, reviewer, *, confirmed=False):
    """Only reconstruct the already completed review explicitly confirmed by its user."""
    from alpr.data.charset import canonical_bytes
    from alpr.data.delivery import qa_status, verify_bundle
    from alpr.data.prepare import file_sha256
    from alpr.data.source_pool import atomic_json
    if confirmed is not True or not reviewer.strip() or not proof.get("user_confirmation", "").strip():
        raise ValueError("Explicit prior-review confirmation and identifying reviewer label required.")
    if proof["qa"] != {"N": 100, "reviewed_pass": 100, "random_pass": 80,
                       "difficult_pass": 20, "pass": True}:
        raise ValueError("Prior evidence must state a complete successful QA100 review.")
    before_manifest = check_identity(output, proof, snapshot)
    verified = verify_bundle(output, contract)
    rows = load_json(output / "qa-review.json")
    actual = [(row["sample_id"], row["selection"], row["expected_text"]) for row in rows]
    if len(rows) != 100 or actual != frozen_qa_selection(output):
        raise ValueError("QA IDs/order/categories/text differ from the original frozen QA100.")
    for row in rows:
        if (row.get("bbox_correct") is False or row.get("text_correct") is False
                or (row.get("observed_text") and row["observed_text"] != row["expected_text"])):
            raise ValueError("Existing review contains a conflicting result; refusing to overwrite.")
    evidence_path = output / "qa-recovery.json"
    if evidence_path.exists():
        evidence = load_json(evidence_path)
        if evidence.get("prior_run") != proof:
            raise ValueError("Existing recovery evidence refers to a different prior run.")
        if qa_status(output)["pass"]:
            return evidence
    backup = output / "qa-review.before-recovery.json"
    if not backup.exists():
        backup.write_bytes((output / "qa-review.json").read_bytes())
    evidence = {
        "recovery_version": "user-confirmed-qa100-recovery-v1",
        "recovered_at": datetime.now(timezone.utc).isoformat(),
        "basis": "Explicit user confirmation and the successful prior-run log supplied in this conversation.",
        "original_raw_review_file_recovered": False,
        "new_visual_review_performed": False,
        "original_reviewer_name_and_per_row_timestamps": "NOT_AVAILABLE",
        "confirmation_reviewer_label": reviewer.strip(),
        "prior_run": proof,
        "code_snapshot": snapshot,
        "data_manifest_sha256_before": before_manifest,
        "qa_before_sha256": file_sha256(backup),
        "qa_selection_sha256": hashlib.sha256(canonical_bytes(actual)).hexdigest(),
        "artifact_verification": verified["status"],
    }
    atomic_json(evidence_path, evidence)
    for row in rows:
        row.update(
            observed_text=row["expected_text"], bbox_correct=True, text_correct=True,
            reviewer=reviewer.strip(),
            review_method="reconstructed_from_user_confirmed_prior_review",
            recovery_evidence="qa-recovery.json",
            notes="Reconstructed after session loss from the user's confirmation that all 100 texts matched and all bboxes were correct. Original input file/timestamps were not recovered.",
        )
    atomic_json(output / "qa-review.json", rows)
    result = qa_status(output)
    if not result["pass"]:
        raise RuntimeError("Reconstructed review failed validation; do not package.")
    print("QA reconstructed from the user's prior-review confirmation:", result, flush=True)
    return evidence


def run_recovery(code_root, snapshot, *, input_root=Path("/kaggle/input"),
                 work_root=Path("/kaggle/working/alpr_A"), reviewer, confirmed=False):
    from alpr.data.delivery import assess_handoff, make_consumer_files, package_handoff
    from alpr.data.prepare import file_sha256
    from alpr.data.source_pool import atomic_json
    from alpr.data.workflow import run_selfchecks
    if confirmed is not True:
        raise ValueError("This recovery is authorized only by the user's explicit prior-review confirmation.")
    proof = PRIOR_RUN
    contract = code_root / "docs/plan/data-contract.json"
    output = restore_saved_bundle(input_root, work_root, "alpr-data-v1", contract, snapshot, proof)
    recover_confirmed_qa(output, contract, snapshot, proof, reviewer, confirmed=confirmed)
    selfchecks = run_selfchecks(code_root, work_root, snapshot)
    handoff = assess_handoff(output, contract, selfchecks, proof["source_version"],
                             source_reviewed=proof["provenance_reviewed"],
                             recipient=proof["recipient"], recipient_confirmed=False)
    if file_sha256(output / "data-manifest.json") != proof["ready_manifest_sha256"]:
        raise ValueError("Final manifest differs from the prior successful run; packaging refused.")
    if not handoff["ready_for_recipient_smoke"]:
        raise ValueError("Handoff gates are incomplete; read handoff-status.json.")
    make_consumer_files(output, code_root, snapshot)
    handoff["qa_recovery"] = {
        "evidence": "qa-recovery.json", "original_raw_review_file_recovered": False,
        "basis": "Prior successful log and explicit user confirmation; not a new visual review.",
    }
    atomic_json(output / "handoff-status.json", handoff)
    with (output / "W1_A_to_B.md").open("a", encoding="utf-8") as handle:
        handle.write("\nQA recovery: reconstructed from the user's confirmation and prior successful log. "
                     "Original review input file/timestamps were lost. See qa-recovery.json.\n")
    exports = work_root / "exports/alpr-data-v1"
    packages = package_handoff(output, exports, handoff)
    comparisons = {
        name: {"same_sha256_as_prior_zip": value["sha256"] == proof["packages"][name]["sha256"],
               "same_size_as_prior_zip": value["size_bytes"] == proof["packages"][name]["size_bytes"]}
        for name, value in packages.items()
    }
    report = {"qa_recovery_evidence": str(output / "qa-recovery.json"),
              "G1": handoff["G1"], "recipient_confirmed": False,
              "packages": packages, "comparison_to_prior_run": comparisons,
              "all_zip_bytes_match_prior_run": all(row["same_sha256_as_prior_zip"] for row in comparisons.values())}
    atomic_json(output / "recovery-result.json", report)
    # Small separate backup; QA evidence is deliberately outside the B/C and D ZIPs.
    evidence_zip = exports / "alpr-A-recovery-evidence.zip"
    with zipfile.ZipFile(evidence_zip, "w", compression=zipfile.ZIP_DEFLATED) as handle:
        for name in ["qa-review.json", "qa-review.before-recovery.json", "qa-recovery.json",
                     "recovery-result.json", "handoff-status.json", "W1_A_to_B.md",
                     "source-reference.json", "data-manifest.json", "split-manifest.json",
                     "preparation-report.json"]:
            if (output / name).is_file():
                handle.write(output / name, arcname=name)
        handle.write(exports / "packages.json", arcname="packages.json")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    print("Outputs:", exports, flush=True)
    print("Save this notebook version WITH output files before stopping the session.", flush=True)
    return report


if __name__ == "__main__":
    if "CODE_ROOT" not in globals() or "CODE_SNAPSHOT" not in globals():
        raise RuntimeError("Use A_restore_confirmed_QA.ipynb, or run the ORIGINAL A notebook bootstrap first.")
    recovery_result = run_recovery(
        CODE_ROOT, CODE_SNAPSHOT,
        reviewer=globals().get("RECOVERY_REVIEWER", "minh3m25 (user-confirmed recovery in chat)"),
        confirmed=globals().get("RECOVERY_CONFIRMED", False),
    )
