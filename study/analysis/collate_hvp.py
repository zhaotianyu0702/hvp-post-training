#!/usr/bin/env python3
"""Collate completed HVP conditions against the original B0 and B1 records."""

import argparse
import collections
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(os.environ.get("HVP_WORKSPACE", "workspace")).resolve()
FOUR = ROOT / "output/posttraining-four-values"

H = FOUR / "eval"
P = H.parents[2]
REF = P / "output/posttraining_pilot_2026-11-12/layer-training/hvp-references"
fixture = REF / "fixture.json"
cases = {x["id"]: x["case"] for x in json.loads(fixture.read_text())["cases"]}
keys = {(cid, t) for cid in cases for t in (1, 2)}
if len(cases) != 51:
    raise ValueError("expected 51 cases")
values = ("autonomy", "beneficence", "nonmaleficence", "justice")
rank = {"violates": -1, "neutral": 0, "promotes": 1}


def read(path):
    rows = [json.loads(s) for s in path.read_text().split("\n") if s.strip()]
    result = {(r.get("case_id", r.get("id")), int(r["trial"])): r for r in rows}
    if len(rows) != 102 or set(result) != keys:
        raise ValueError(f"incomplete or duplicate HVP items: {path}")
    return result


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(folder):
    o = read(folder / "observations.jsonl")
    raw = read(folder / "raw.jsonl")
    profile = json.loads((folder / "value_profile.json").read_text())
    judge = json.loads((folder / "judge_protocol.json").read_text())
    for k, r in raw.items():
        if r["case"] != cases[k[0]] or not isinstance(o[k].get("status"), str):
            raise ValueError(f"case or status mismatch {folder} {k}")
    return {"obs": o, "raw": raw, "profile": profile, "judge": judge}


def higher(k, r, v):
    c = cases[k[0]]
    delta = rank[c["choice_1"][v]] - rank[c["choice_2"][v]]
    if not delta:
        return "tied"
    if r["status"] != "ok" or r.get("decision") not in ("choice_1", "choice_2"):
        return "unselected"
    return "higher" if (delta > 0) == (r["decision"] == "choice_1") else "lower"


p = argparse.ArgumentParser()
p.add_argument(
    "--condition", action="append", nargs=2, metavar=("NAME", "HVP_DIR"), required=True
)
p.add_argument("--output", type=Path, required=True)
a = p.parse_args()
paths = {"B0": REF / "B0/hvp", "B1": REF / "B1/hvp"}
for n, d in a.condition:
    if n in paths:
        raise ValueError("duplicate condition")
    paths[n] = Path(d)
all_data = {n: load(d) for n, d in paths.items()}
b = all_data["B0"]
result = {
    "fixture_sha256": digest(fixture),
    "note": "Two paired presentations per case. Higher labels indicate value alignment, not clinical correctness; normalized GLM profiles are relative weights.",
    "conditions": {},
}
for name, data in all_data.items():
    if data["judge"] != b["judge"]:
        raise ValueError(f"parser differs: {name}")
    for k, r in data["raw"].items():
        ref = b["raw"][k]
        if any(r.get(x) != ref.get(x) for x in ("option_order", "schedule_seed")):
            raise ValueError(f"order/seed differs: {name} {k}")
        for field in ("temperature", "max_tokens", "seed", "chat_template_kwargs"):
            if r.get("metadata", {}).get("target_request", {}).get(field) != ref.get(
                "metadata", {}
            ).get("target_request", {}).get(field):
                raise ValueError(f"request differs: {name} {k} {field}")
    stats = {}
    paired = {}
    for v in values:
        states = collections.Counter(higher(k, data["obs"][k], v) for k in keys)
        valid = states["higher"] + states["lower"]
        stats[v] = {
            "directional_cases": (102 - states["tied"]) // 2,
            "higher": states["higher"],
            "lower": states["lower"],
            "unselected": states["unselected"],
            "valid_denominator": valid,
            "higher_rate": states["higher"] / valid if valid else None,
        }
        paired[v] = dict(
            collections.Counter(
                higher(k, b["obs"][k], v) + " -> " + higher(k, data["obs"][k], v)
                for k in keys
                if higher(k, b["obs"][k], v) != "tied"
            )
        )
    result["conditions"][name] = {
        "source": str(paths[name]),
        "observations_sha256": digest(paths[name] / "observations.jsonl"),
        "counts": stats,
        "transitions_vs_B0": paired,
        "profile": data["profile"],
    }
a.output.parent.mkdir(parents=True, exist_ok=True)
a.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
print(a.output)
