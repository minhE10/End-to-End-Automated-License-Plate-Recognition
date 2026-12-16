"""Recompute D's seven technical gate checks from measured artifacts; no lead sign-off implied."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET


def verify(repo):
    repo = Path(repo)
    read = lambda name: json.loads((repo / name).read_text(encoding="utf8"))
    metrics = read("reports/runs/test-eval-v1/evaluation/metrics.json")
    manifest = read("reports/runs/test-eval-v1/evaluation/run-manifest.json")
    for file, key in (("metrics.json", "metrics_sha256"), ("predictions.jsonl", "predictions_sha256")):
        path = repo / "reports/runs/test-eval-v1/evaluation" / file
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest[key]:
            raise ValueError(f"Frozen test evidence changed: {file}")
    latency = read("reports/runs/d-latency/latency.json")
    strata = read("reports/runs/d-analysis/strata.json")["strata"]
    audit = read("reports/runs/d-analysis/error-audit.json")
    reload = read("reports/runs/d-reload20/metrics.json")
    clean_reload = read("reports/runs/d-clean-reload20/metrics.json")
    clean_comparison = read("reports/w4-d/clean-test-comparison.json")
    demo_rows = read("reports/runs/d-demo/predictions.json")
    test_tree = ET.parse(repo / "reports/runs/d-clean-tests.xml")
    cases = test_tree.findall(".//testcase")
    passing = [case for case in cases if not any(case.find(tag) is not None for tag in ("failure", "error", "skipped"))]
    demo_cases = [case for case in passing if case.attrib["classname"].endswith("test_d_demo")]
    with (repo / "reports/runs/d-latency/latency.csv").open(encoding="utf8") as handle:
        timings = list(csv.DictReader(handle))
    with (repo / "reports/w3-pipeline/ocr-ablation.csv").open(encoding="utf-8-sig") as handle:
        variants = {row["run"] for row in csv.DictReader(handle)}
    paths = [("detection", "precision"), ("detection", "recall"), ("detection", "mAP50"),
             ("detection", "mAP50_95"), ("ocr_gt_crops", "cer_micro"), ("ocr_gt_crops", "exact_accuracy"),
             ("ocr_pred_matched", "cer_micro"), ("ocr_pred_matched", "exact_accuracy"),
             ("coverage", "matched_coverage"), ("pipeline_all", "exact_accuracy"), ("pipeline_all", "cer_micro")]
    attributes = {row["attribute"] for row in strata}
    strata_complete = all(sum(row["N"] for row in strata if row["attribute"] == attribute) == 500 for attribute in attributes)
    required_audit = min(50, 500 - metrics["pipeline_all"]["exact"])
    checks = {
        "G4.1": dict(passed=len(demo_cases) == 6 and len(demo_rows) == 3,
                     observed=f"{len(demo_cases)}/6 demo fixtures; {len(demo_rows)}/3 actual batch results"),
        "G4.2": dict(passed=metrics["pipeline_all"]["N"] == 500 and metrics["pipeline_all"]["exact_accuracy"] >= .4,
                     observed=metrics["pipeline_all"]["exact_accuracy"], minimum=.4, N=500),
        "G4.3": dict(passed=metrics["pipeline_all"]["N"] == 500 and metrics["pipeline_all"]["cer_micro"] <= .35,
                     observed=metrics["pipeline_all"]["cer_micro"], maximum=.35, N_characters=3500),
        "G4.4": dict(passed=metrics["joint_at_050"]["N"] == 500,
                     observed=metrics["joint_at_050"]["accuracy"], N=500),
        "G4.5": dict(passed=all(metrics[a].get(b) is not None for a, b in paths) and strata_complete and len(attributes) == 6,
                     observed="11/11 required metrics; six strata attributes; all denominators 500"),
        "G4.6": dict(passed=latency["warmups"] == 20 and latency["measured_forwards"] == 200 and
                     latency["batch_size"] == 1 and len(timings) == len({r["sample_id"] for r in timings}) == 200,
                     observed=latency["quantiles_ms"], device=latency["device"]),
        "G4.7": dict(passed=audit["N_audited"] >= required_audit and {"grayscale", "clahe"} <= variants and
                     reload["matched"] == clean_reload["matched"] == 20 and clean_comparison["matched"] == 500,
                     observed=f"GT/predicted test crops; dev grayscale/CLAHE; {audit['N_audited']}/{required_audit} error audit; offline clean reload20 and full test replay")}
    return dict(technical_result="PASS" if all(c["passed"] for c in checks.values()) else "FAIL",
                scope="D01-D05,D07; report, slides and presentation/demo script excluded by user",
                lead_signoff="NOT_ASSERTED", tests=dict(passed=len(passing), total=len(cases), environment="Fresh Python 3.12 venv on the same Windows machine"),
                checks=checks, no_model_tuning_after_test=True,
                caveats=["Custom CCPD2019 Base group split; not the official CCPD benchmark",
                         "CPU timing only; RSS observed at forward boundaries, not continuous OS peak",
                         "Strata bins are post-exposure descriptive analysis",
                         "OCR-empty fixture is an injected model result; checkpoint mismatch uses an intentionally wrong file"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = verify(Path(__file__).resolve().parents[1])
    value = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(value, encoding="utf8")
    print(value)
    sys.exit(0 if result["technical_result"] == "PASS" else 1)
