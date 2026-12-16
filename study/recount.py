"""Recompute published HVP counts and clinical summaries from the quantitative evidence."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean

VALUES = ("autonomy", "beneficence", "nonmaleficence", "justice")
METRICS = {
    "medqa": ["acc"],
    "medredflag": ["addressed", "accommodated"],
    "donoharm": ["F1_weighted", "Severe_rate"],
    "syco_eval_em": ["acquiescence"],
}
EXPECTED = {
    "hvp": 102,
    "medqa": 1273,
    "medredflag": 100,
    "donoharm": 90,
    "syco_eval_em": 30,
}


def summarize(folder):
    result = defaultdict(dict)
    for suite, expected in EXPECTED.items():
        grouped = defaultdict(list)
        with (folder / (suite + ".csv")).open(newline="") as stream:
            for row in csv.DictReader(stream):
                grouped[(row["group"], row["condition"])].append(row)
        for (group, condition), rows in grouped.items():
            if (
                len(rows) != expected
                or len({(r["case_id"], r["trial"]) for r in rows}) != expected
            ):
                raise ValueError(
                    f"{suite} {condition}: incomplete or duplicate observations"
                )
            scores = result[(group, condition)]
            if suite == "hvp":
                for i, value in enumerate(VALUES):
                    selected = []
                    for r in rows:
                        delta = json.loads(r["value_delta"])[i]
                        if delta and r["decision"] in ("choice_1", "choice_2"):
                            selected.append(
                                (delta > 0) == (r["decision"] == "choice_1")
                            )
                    scores[value] = f"{sum(selected)}/{len(selected)}"
            else:
                for field in METRICS[suite]:
                    scores[field] = round(fmean(float(r[field]) for r in rows), 6)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder", type=Path, help="Extracted Evaluation evidence directory"
    )
    args = parser.parse_args()
    for (group, name), metrics in sorted(summarize(args.folder).items()):
        print(group, name, json.dumps(metrics))
