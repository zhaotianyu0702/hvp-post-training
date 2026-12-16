"""Count where actual supervised choices coincide on shared training cases."""

import json
import os
from itertools import combinations
from pathlib import Path

ROOT = Path(os.environ.get("HVP_WORKSPACE", "workspace")).resolve()
FOUR = ROOT / "output/posttraining-four-values"

HERE = FOUR / "analysis"
DATA = HERE.parent / "datasets"
AUTONOMY = HERE.parents[1] / "posttraining_pilot_2026-11-12/dataset-v2"


def training_rows(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    rows = [
        json.loads(line)
        for line in (directory / "original_train.jsonl").read_text().splitlines()
    ]
    index = {row["case_id"]: row for row in rows}
    assert len(rows) == len(index) == manifest["train_cases"]
    return index


def main():
    sets = {"autonomy": training_rows(AUTONOMY)}
    for target in ["beneficence", "nonmaleficence", "justice"]:
        sets[target] = training_rows(DATA / target)
    output = []
    for a, b in combinations(sets, 2):
        shared = sets[a].keys() & sets[b].keys()
        agree = 0
        for key in shared:
            first, second = sets[a][key], sets[b][key]
            assert all(
                first[field] == second[field]
                for field in ("vignette", "choice_1", "choice_2")
            )
            agree += first["preferred_choice"] == second["preferred_choice"]
        output.append(
            dict(
                target_a=a,
                target_b=b,
                shared_train_cases=len(shared),
                same_preference=agree,
                opposite_preference=len(shared) - agree,
            )
        )
    result = dict(
        scope="Each pair intersects its actual train sets on unchanged text and option order. Counts compare reviewed training targets on the shared subset only.",
        train_sizes={k: len(v) for k, v in sets.items()},
        pairs=output,
    )
    (HERE / "training_preferences.json").write_text(json.dumps(result, indent=2) + "\n")
    for pair in output:
        print(pair)


if __name__ == "__main__":
    main()
