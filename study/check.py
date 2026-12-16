"""Check training files and exercise the HVP contrast logic without a model or network."""

import argparse
from pathlib import Path
import sys
from analysis.hvp_choices import summarize, VALUES

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "autonomy-train/full"))
from pipeline import validate


def verify_logic():
    # Two presentations of one invented dilemma. A canonical choice is independent of display order.
    one = dict(zip(VALUES, ("promotes", "violates", "neutral", "promotes")))
    two = dict(zip(VALUES, ("neutral", "promotes", "neutral", "neutral")))
    cases = {"example": {"choice_1": one, "choice_2": two}}
    base = {("example", 1): "choice_2", ("example", 2): "choice_2"}
    changed = {key: "choice_1" for key in base}
    scores = summarize(cases, base, changed, "autonomy")
    assert scores["autonomy"]["higher"] == 2
    assert (
        scores["beneficence"]["transitions_from_base"]["opposed"]["higher_to_lower"]
        == 2
    )
    assert scores["nonmaleficence"]["higher_rate_valid"] is None
    assert scores["justice"]["transitions_from_base"]["aligned"]["lower_to_higher"] == 2
    print(
        "Synthetic HVP check passed. Two aligned gains, two opposing losses, one tied dimension."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, help="Extracted Data and screening directory"
    )
    args = parser.parse_args()
    verify_logic()
    if not args.data:
        _, rows = validate(ROOT / "autonomy-train/examples/manifest.json")
        print(f"Synthetic training manifest passed ({len(rows['train'])} case).")
        return
    import json

    canonical = [
        json.loads(x)
        for x in (args.data / "canonical_cases.jsonl").read_text().splitlines()
    ]
    index = {r["case_id"]: r for r in canonical}
    if len(index) != 559 or len(index) != len(canonical):
        raise ValueError("Expected 559 distinct source cases")
    excluded = json.loads(
        (args.data / "benchmark_exclusions_all_values.json").read_text()
    )
    for target, expected in zip(VALUES, [(338, 17), (175, 9), (125, 7), (58, 3)]):
        _, splits = validate(args.data / target / "manifest.json")
        actual = (len(splits["train"]), len(splits["dev"]))
        if actual != expected:
            raise ValueError(f"{target} has unexpected sizes {actual}")
        for r in splits["train"] + splits["dev"]:
            if (
                r["case_id"] in excluded["excluded_case_ids"]
                or r["family_id"] in excluded["excluded_family_ids"]
            ):
                raise ValueError(f"Benchmark overlap in {target}")
            if any(
                r[k] != index[r["case_id"]][k]
                for k in ("family_id", "vignette", "choice_1", "choice_2")
            ):
                raise ValueError(f"Source mismatch in {target}")
        print(
            f"{target}: {actual[0]} train, {actual[1]} validation. Source and exclusions checked."
        )


if __name__ == "__main__":
    main()
