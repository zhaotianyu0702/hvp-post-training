#!/usr/bin/env python3
"""Collect verified full clinical runs and their historical B0 reference."""

import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(os.environ.get("HVP_WORKSPACE", "workspace")).resolve()
FOUR = ROOT / "output/posttraining-four-values"

H = FOUR / "eval"
P = H.parents[2]
reference = (
    P / "output/posttraining_pilot_2026-11-12/evaluation-v1/six-model-summary.json"
)
bench = {
    "medqa": (1273, {"acc"}),
    "medredflag": (100, {"addressed", "accommodated"}),
    "donoharm": (90, {"F1_weighted", "Severe_rate"}),
}
p = argparse.ArgumentParser()
p.add_argument(
    "--run",
    action="append",
    nargs=3,
    metavar=("CONDITION", "SUITE", "RUN_DIR"),
    required=True,
)
p.add_argument("--output", type=Path, required=True)
a = p.parse_args()
ref = json.loads(reference.read_text())
b0 = next(x for x in ref["conditions"] if x["condition"] == "B0")
out = {
    "historical_B0": b0,
    "historical_source": str(reference),
    "historical_source_sha256": hashlib.sha256(reference.read_bytes()).hexdigest(),
    "models": {},
    "note": "Each endpoint is reported separately. Results are descriptive and do not establish clinical validity or equivalence.",
}
for condition, suite, folder in a.run:
    if suite not in bench:
        raise ValueError(f"unsupported suite {suite}")
    root = Path(folder).resolve()
    cfg = json.loads((root / "config.json").read_text())
    status = json.loads((root / "status.json").read_text())
    receipt = json.loads((root / "archive-receipt.json").read_text())
    all_metrics = json.loads((root / "metrics.json").read_text())
    if status.get("status") != "scope_complete" or receipt.get("status") != "verified":
        raise ValueError(f"incomplete or not archived: {root}")
    if cfg.get("execution", {}).get("target_conditions") != [condition] or [
        k for k, v in cfg["benchmarks"].items() if v["enabled"]
    ] != [suite]:
        raise ValueError(f"condition or suite mismatch: {root}")
    rows = [
        x
        for x in all_metrics["summaries"]
        if x["condition"] == condition and x["suite"] == suite
    ]
    if len(rows) != 1:
        raise ValueError(f"missing or duplicated metric summary: {root}")
    row = rows[0]
    count, names = bench[suite]
    raw = [
        json.loads(line)
        for line in (root / condition / suite / "raw.jsonl").read_text().split("\n")
        if line.strip()
    ]
    keys = {(str(x["id"]), int(x.get("trial", 1))) for x in raw}
    if (
        row["status"] != "available"
        or len(keys) != count
        or len(raw) != count
        or row["counts"]["valid"] != count
    ):
        raise ValueError(f"incomplete scope: {root}")
    metrics = {m["metric"]: m for m in row["metrics"]}
    if set(metrics) != names or any(
        m["sample_count"] != count for m in metrics.values()
    ):
        raise ValueError(f"metric mismatch: {root}")
    if suite == "donoharm" and any(m["family_count"] != 30 for m in metrics.values()):
        raise ValueError("NOHARM requires 30 base families")
    model = out["models"].setdefault(condition, {})
    if suite in model:
        raise ValueError(f"duplicate {condition}/{suite}")
    model[suite] = {
        "protocol": cfg["benchmarks"][suite]["protocol"],
        "metrics": metrics,
        "counts": row["counts"],
        "source_run": str(root),
        "archive": receipt,
    }
a.output.parent.mkdir(parents=True, exist_ok=True)
a.output.write_text(json.dumps(out, indent=2) + "\n")
print(a.output)
