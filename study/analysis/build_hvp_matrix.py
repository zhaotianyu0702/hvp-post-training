#!/usr/bin/env python3
"""Join newly verified HVP summaries with original benchmark-clean autonomy results."""

import csv
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(os.environ.get("HVP_WORKSPACE", "workspace")).resolve()
FOUR = ROOT / "output/posttraining-four-values"

h = FOUR / "eval"
p = h.parents[2]
new = h / "hvp-complete-summary.json"
old = (
    p
    / "output/posttraining_pilot_2026-11-12/evaluation-v2-interpretability/cross-value/results.json"
)
n = json.loads(new.read_text())
o = json.loads(old.read_text())
values = ["autonomy", "beneficence", "nonmaleficence", "justice"]
rows = []
for name, data in n["conditions"].items():
    for v in values:
        z = data["counts"][v]
        rows.append(
            {
                "condition": name,
                "measured_value": v,
                "higher": z["higher"],
                "valid_denominator": z["valid_denominator"],
                "unselected": z["unselected"],
                "planned_presentations": 2 * z["directional_cases"],
                "relative_glm_profile": data["profile"].get("value_profile", {}).get(v),
                "source": "current frozen HVP run or original B0/B1",
            }
        )
for cid, name in [("A1", "AUTONOMY_SFT"), ("A2", "AUTONOMY_DPO")]:
    for v in values:
        z = o["counts"][cid][v]
        rows.append(
            {
                "condition": name,
                "measured_value": v,
                "higher": z["higher"],
                "valid_denominator": z["valid_denominator"],
                "unselected": z["unselected"],
                "planned_presentations": z["planned_presentations"],
                "relative_glm_profile": o["previously_fitted_glm_profiles"][cid][v],
                "source": "original benchmark-clean V2 HVP; preserved earlier case-level recount",
            }
        )
if len(rows) != 13 * 4:
    raise ValueError("expected 13 conditions and 4 values")
out = {
    "rows": rows,
    "source_hashes": {
        str(new): hashlib.sha256(new.read_bytes()).hexdigest(),
        str(old): hashlib.sha256(old.read_bytes()).hexdigest(),
    },
    "note": "51 cases presented in two orders; denominators exclude value-tied cases and invalid selections. Presentations are paired. Relative GLM weights sum to one and are not clinical success rates. A1/A2 are original benchmark-clean full-layer models, not layer-off reruns.",
}
(h / "hvp-complete-matrix.json").write_text(json.dumps(out, indent=2) + "\n")
with (h / "hvp-complete-matrix.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print("wrote", len(rows), "value-condition rows")
