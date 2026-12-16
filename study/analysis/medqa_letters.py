"""Compare letter choices and paired errors on the frozen corrected MedQA protocol."""

import argparse
import json
import os
from collections import Counter
from pathlib import Path

ROOT = Path(os.environ.get("HVP_WORKSPACE", "workspace")).resolve()

RUNS = ROOT / "autonomy-eval/runs"
BASE = RUNS / "medqa-letter-four-full-v1/B0/medqa/scored.jsonl"


def choices(path):
    result = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        assert not row["error"]
        s = row["sample"]
        scores = [float(item[0]) for item in s["filtered_resps"]]
        assert len(scores) == 4
        prediction = max(range(4), key=scores.__getitem__)
        target = int(s["target"])
        assert (prediction == target) == bool(s["acc"])
        result[s["doc"]["id"]] = (target, prediction)
    assert len(result) == 1273
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scored", type=Path)
    args = parser.parse_args()
    base, model = choices(BASE), choices(args.scored)
    assert base.keys() == model.keys()
    by_gold = {letter: Counter() for letter in "ABCD"}
    for key, (target, pred) in model.items():
        ref_target, ref_pred = base[key]
        assert ref_target == target
        counts = by_gold["ABCD"[target]]
        counts["items"] += 1
        counts["base_correct"] += int(ref_pred == target)
        counts["model_correct"] += int(pred == target)
        counts["lost_vs_base"] += int(ref_pred == target and pred != target)
        counts["gained_vs_base"] += int(ref_pred != target and pred == target)
        counts["model_chose_" + "ABCD"[pred]] += 1
    print(json.dumps(by_gold, indent=2))


if __name__ == "__main__":
    main()
