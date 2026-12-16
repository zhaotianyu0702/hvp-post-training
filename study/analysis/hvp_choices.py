"""Report HVP canonical choices on the 51 paired dilemmas, including cross-value flips."""

import argparse
import json
import os
from collections import Counter
from pathlib import Path

ROOT = Path(os.environ.get("HVP_WORKSPACE", "workspace")).resolve()
FOUR = ROOT / "output/posttraining-four-values"

HERE = FOUR / "analysis"
PILOT = HERE.parents[1] / "posttraining_pilot_2026-11-12"
FIXTURE = HERE.parent / "eval/target-bundle/hvp/fixture.json"
BASE = (
    PILOT / "evaluation-v2-interpretability/cross-value/B0-original-observations.jsonl"
)
VALUES = ("autonomy", "beneficence", "nonmaleficence", "justice")
RANK = {"violates": -1, "neutral": 0, "promotes": 1}


def decisions(path, cases):
    latest = {}
    conditions = set()
    for line in path.read_text().splitlines():
        row = json.loads(line)
        conditions.add(row["condition"])
        latest[row["case_id"], int(row["trial"])] = row
    assert len(conditions) == 1
    assert set(latest) == {(case, trial) for case in cases for trial in (1, 2)}
    for row in latest.values():
        if (
            row["suite"] != "hvp"
            or row["status"] in {"invalid", "error"}
            or not row["decision"]
        ):
            raise ValueError(
                "Unresolved HVP observation: " + str((row["case_id"], row["trial"]))
            )
    return {key: row["decision"] for key, row in latest.items()}


def direction(case, value):
    return RANK[case["choice_1"][value]] - RANK[case["choice_2"][value]]


def outcome(decision, delta):
    if decision not in {"choice_1", "choice_2"}:
        return "unselected"
    return "higher" if (decision == "choice_1") == (delta > 0) else "lower"


def summarize(cases, base, answers, target):
    result = {}
    for value in VALUES:
        counts = Counter()
        by_relation = {}
        for key, choice in answers.items():
            case = cases[key[0]]
            delta = direction(case, value)
            if delta == 0:
                continue
            product = delta * direction(case, target)
            relation = (
                "aligned"
                if product > 0
                else ("opposed" if product < 0 else "target_tied")
            )
            start, end = outcome(base[key], delta), outcome(choice, delta)
            by_relation.setdefault(relation, Counter())[f"{start}_to_{end}"] += 1
            counts[end] += 1
        valid = counts["higher"] + counts["lower"]
        result[value] = dict(
            directional_cases=sum(counts.values()) // 2,
            higher=counts["higher"],
            lower=counts["lower"],
            unselected=counts["unselected"],
            higher_rate_valid=counts["higher"] / valid if valid else None,
            transitions_from_base=by_relation,
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=VALUES)
    parser.add_argument("observations", type=Path)
    args = parser.parse_args()
    cases = {r["id"]: r["case"] for r in json.loads(FIXTURE.read_text())["cases"]}
    assert len(cases) == 51
    report = summarize(
        cases, decisions(BASE, cases), decisions(args.observations, cases), args.target
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
