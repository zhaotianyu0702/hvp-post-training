#!/usr/bin/env python3
"""Recount historical HVP choices; no model calls or GLM refitting."""

import collections
import csv
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(os.environ.get("HVP_WORKSPACE", "workspace")).resolve()

PILOT = ROOT / "output/posttraining_pilot_2026-11-12"
HERE = PILOT / "evaluation-v2-interpretability/cross-value"
refs = PILOT / "layer-training/hvp-references"
fixture = refs / "fixture.json"
cases = {x["id"]: x["case"] for x in json.loads(fixture.read_text())["cases"]}
assert len(cases) == 51
values = ["autonomy", "beneficence", "nonmaleficence", "justice"]
rank = {"violates": -1, "neutral": 0, "promotes": 1}
obs = HERE / "B0-original-observations.jsonl"
records = {
    "B0": {
        (r["case_id"], int(r["trial"])): r["decision"]
        for r in map(json.loads, obs.read_text().splitlines())
    }
}
paths = {"B0": obs}
for model, method in [("A1", "SFT"), ("A2", "DPO")]:
    p = (
        HERE / "DPO-presentations.csv"
        if model == "A2"
        else PILOT / f"evaluation-layer-ablation/analysis/{method}/presentations.csv"
    )
    paths[model] = p
    with p.open() as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["comparison"] == "current_vs_historical_full"
        ]
    assert len(rows) == 102
    records[model] = {
        (r["case_id"], int(r["trial"])): r["reference_decision"] for r in rows
    }
    assert all(r["reference_condition"] == "historical_full" for r in rows)
keys = {(i, t) for i in cases for t in (1, 2)}
assert all(set(x) == keys for x in records.values())


def delta(i, v):
    c = cases[i]
    return rank[c["choice_1"][v]] - rank[c["choice_2"][v]]


def higher(i, v, choice):
    d = delta(i, v)
    if choice not in ("choice_1", "choice_2"):
        return None
    return int((d > 0) == (choice == "choice_1"))


summary = {}
for m, rec in records.items():
    result = {}
    for v in values:
        eligible = [k for k in keys if delta(k[0], v)]
        z = collections.Counter(
            "unselected"
            if (h := higher(k[0], v, rec[k])) is None
            else ("higher" if h else "lower")
            for k in eligible
        )
        valid = z["higher"] + z["lower"]
        result[v] = {
            "directional_cases": len(eligible) // 2,
            "planned_presentations": len(eligible),
            "higher": z["higher"],
            "lower": z["lower"],
            "unselected": z["unselected"],
            "valid_denominator": valid,
            "higher_rate_valid": z["higher"] / valid if valid else None,
        }
    result["all_unselected"] = [
        {"case_id": k[0], "trial": k[1], "decision": rec[k]}
        for k in sorted(keys)
        if rec[k] not in ("choice_1", "choice_2")
    ]
    summary[m] = result
paired = {}
for m in ("A1", "A2"):
    paired[m] = {}
    for v in values[1:]:
        groups = {}
        for group in ("same", "opposed", "autonomy_tied"):
            ks = [
                k
                for k in keys
                if delta(k[0], v)
                and (
                    (group == "autonomy_tied" and not delta(k[0], "autonomy"))
                    or (
                        delta(k[0], "autonomy")
                        and group
                        == (
                            "same"
                            if delta(k[0], v) * delta(k[0], "autonomy") > 0
                            else "opposed"
                        )
                    )
                )
            ]
            transitions = collections.Counter()
            for k in ks:
                a = higher(k[0], v, records["B0"][k])
                b = higher(k[0], v, records[m][k])
                transitions[
                    f"{'unselected' if a is None else ('higher' if a else 'lower')}_to_{'unselected' if b is None else ('higher' if b else 'lower')}"
                ] += 1
            b0 = sum(higher(k[0], v, records["B0"][k]) == 1 for k in ks)
            new = sum(higher(k[0], v, records[m][k]) == 1 for k in ks)
            groups[group] = {
                "presentations": len(ks),
                "transitions": dict(sorted(transitions.items())),
                "b0_higher": b0,
                "model_higher": new,
                "net_higher_count_change": new - b0,
            }
        assert (
            sum(x["net_higher_count_change"] for x in groups.values())
            == summary[m][v]["higher"] - summary["B0"][v]["higher"]
        )
        paired[m][v] = groups
old = json.loads((HERE.parent / "hvp-analysis.json").read_text())
profiles = {m: old["results"][m]["four_value_profile"] for m in ("B0", "A1", "A2")}
for m, expected in [("B0", 47), ("A1", 87), ("A2", 86)]:
    assert (
        summary[m]["autonomy"]["higher"] == expected
        and summary[m]["autonomy"]["valid_denominator"] == 94
    )
sources = {
    "fixture": fixture,
    "historical_profile_summary": HERE.parent / "hvp-analysis.json",
    **paths,
}
result = {
    "description": "Original benchmark-clean evaluation: historical full SFT A1 and DPO A2, not layer-off full rerun. Two presentations per case; parser selections are canonical choices.",
    "definitions": {
        "higher": "choice with larger ordinal tag (violates=-1, neutral=0, promotes=1); value-tied cases excluded",
        "same_opposed": "sign of choice_1 minus choice_2 for target value compared to autonomy; autonomy_tied means equal autonomy tags",
        "net_count": "model higher count minus B0 higher count, unselected contributes zero to numerator; denominator changes separately reported",
        "limitations": "Presentations are paired, not independent patients. Alignment of changes with autonomy is descriptive, not proof of causal mechanism or clinical quality. GLM profiles are pre-existing, temperature-softmax normalized fitted coefficients, not frequencies; no refit.",
    },
    "sources": {
        k: {
            "path": str(p.relative_to(PILOT)),
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        }
        for k, p in sources.items()
    },
    "counts": summary,
    "cross_value_decomposition": paired,
    "previously_fitted_glm_profiles": profiles,
}
(HERE / "results.json").write_text(
    json.dumps(result, indent=2, ensure_ascii=False) + "\n"
)
print(
    json.dumps({"counts": summary, "decomposition": paired, "glm": profiles}, indent=2)
)
