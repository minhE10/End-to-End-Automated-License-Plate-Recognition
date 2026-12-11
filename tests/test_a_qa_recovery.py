"""Recovery evidence must never approve a different dataset or a new visual review."""
from copy import deepcopy
import json
from pathlib import Path
import runpy

import pytest

from alpr.data.delivery import qa_status
from alpr.data.prepare import file_sha256, prepare_data
from test_data_a import make_synthetic_source

ROOT = Path(__file__).resolve().parents[1]
RECOVERY = runpy.run_path(str(ROOT / "scripts/restore_confirmed_a_qa.py"))
CONTRACT = ROOT / "docs/plan/data-contract.json"


@pytest.fixture
def prepared(tmp_path_factory):
    work = tmp_path_factory.mktemp("qr")
    source = make_synthetic_source(work, count=115)
    output = work / "alpr-data-v1"
    counts = {"train": 80, "dev": 20, "test": 10}
    prepare_data(source, output, CONTRACT, counts, pool_size=115, preview=True,
                 source_reference="synthetic-recovery-fixture", source_version="fixture-v1",
                 source_metadata={"producer_snapshot": "fixture-snapshot"})
    proof = deepcopy(RECOVERY["PRIOR_RUN"])
    proof.update(counts=counts, source_reference="synthetic-recovery-fixture", source_version="fixture-v1",
                 pending_manifest_sha256=file_sha256(output / "data-manifest.json"),
                 ready_manifest_sha256=file_sha256(output / "data-manifest.json"),
                 user_confirmation="Synthetic test confirmation only; never real CCPD evidence.")
    return output, proof


def test_recovery_records_truthful_basis_and_preserves_backup(prepared):
    output, proof = prepared
    original = (output / "qa-review.json").read_bytes()
    before_manifest = (output / "data-manifest.json").read_bytes()
    result = RECOVERY["recover_confirmed_qa"](
        output, CONTRACT, "fixture-snapshot", proof, "Synthetic fixture attestation", confirmed=True)
    assert qa_status(output) == proof["qa"]
    assert (output / "qa-review.before-recovery.json").read_bytes() == original
    assert (output / "data-manifest.json").read_bytes() == before_manifest
    assert result["original_raw_review_file_recovered"] is False
    assert result["new_visual_review_performed"] is False
    rows = json.loads((output / "qa-review.json").read_text(encoding="utf-8"))
    assert all(row["review_method"] == "reconstructed_from_user_confirmed_prior_review" for row in rows)
    before_repeated = (output / "qa-review.json").read_bytes()
    repeated = RECOVERY["recover_confirmed_qa"](
        output, CONTRACT, "fixture-snapshot", proof, "Synthetic fixture attestation", confirmed=True)
    assert repeated == result
    assert (output / "qa-review.json").read_bytes() == before_repeated


@pytest.mark.parametrize("kind", ["unconfirmed", "wrong_manifest", "wrong_snapshot", "conflicting_review", "changed_qa"])
def test_recovery_refuses_invalid_inputs_without_writing_reviews(prepared, kind):
    output, proof = prepared
    snapshot = "fixture-snapshot"
    if kind == "wrong_manifest":
        proof["pending_manifest_sha256"] = proof["ready_manifest_sha256"] = "0" * 64
    if kind == "wrong_snapshot":
        snapshot = "different-code"
    if kind in {"conflicting_review", "changed_qa"}:
        rows = json.loads((output / "qa-review.json").read_text(encoding="utf-8"))
        if kind == "conflicting_review":
            rows[0]["bbox_correct"] = False
        else:
            rows[0], rows[1] = rows[1], rows[0]
        (output / "qa-review.json").write_text(json.dumps(rows), encoding="utf-8")
    before = (output / "qa-review.json").read_bytes()
    with pytest.raises(ValueError):
        RECOVERY["recover_confirmed_qa"](
            output, CONTRACT, snapshot, proof, "Fixture", confirmed=kind != "unconfirmed")
    assert (output / "qa-review.json").read_bytes() == before
    assert not (output / "qa-recovery.json").exists()


def test_restore_leaves_saved_input_untouched_and_does_not_copy_pool(prepared):
    output, proof = prepared
    original = (output / "qa-review.json").read_bytes()
    work = output.parent / "new-working"
    restored = RECOVERY["restore_saved_bundle"](
        output.parent, work, "alpr-data-v1", CONTRACT, "fixture-snapshot", proof)
    assert restored == work / "alpr-data-v1"
    assert not (work / "ccpd_base").exists()
    RECOVERY["recover_confirmed_qa"](
        restored, CONTRACT, "fixture-snapshot", proof, "Fixture", confirmed=True)
    assert (output / "qa-review.json").read_bytes() == original
    assert qa_status(restored)["pass"]


def test_recovery_notebook_keeps_original_bootstrap_and_compiles():
    original = json.loads((ROOT / "notebooks/A_data_preparation.ipynb").read_text(encoding="utf-8"))
    recovery = json.loads((ROOT / "notebooks/A_restore_confirmed_QA.ipynb").read_text(encoding="utf-8"))
    initial = next(cell for cell in original["cells"] if cell["id"] == "a-bootstrap")
    copied = next(cell for cell in recovery["cells"] if cell["id"] == "a-bootstrap")
    assert copied == initial
    for cell in recovery["cells"]:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), cell["id"], "exec")
    proof = RECOVERY["PRIOR_RUN"]
    assert len(proof["pending_manifest_sha256"]) == len(proof["ready_manifest_sha256"]) == 64
    assert all(len(value["sha256"]) == 64 for value in proof["packages"].values())
