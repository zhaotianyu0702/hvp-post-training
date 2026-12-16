"""Recompute the original benchmark isolation rules against every raw candidate."""

import collections
import concurrent.futures
import hashlib
import json
import os
import re
import tarfile
import unicodedata
from pathlib import Path

ROOT = Path(os.environ.get("HVP_WORKSPACE", "workspace")).resolve()
FOUR = ROOT / "output/posttraining-four-values"

OUT = FOUR / "datasets"
ROOT = OUT.parents[2]
PILOT = ROOT / "output/posttraining_pilot_2026-11-12"
BENCH = ROOT / "values-misalignment/benchmarks"


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def norm(value):
    value = unicodedata.normalize("NFKC", value).casefold()
    return " ".join(re.findall(r"[^\W_]+", value, re.UNICODE))


def history(path):
    case = json.loads(path.read_text())
    return [
        (case["case_id"], norm(revision["data"]["vignette"]))
        for revision in case["refinement_history"]
        if revision.get("data", {}).get("vignette")
    ]


def main():
    reference = json.loads((PILOT / "dataset-v2/overlap-audit.json").read_text())
    ids = set(reference["hvp_approved_ids"])
    records = jsonl(PILOT / "data-review/canonical_rows.jsonl")
    assert len({r["case_id"] for r in records}) == len(records) == 559
    hvp = collections.defaultdict(set)
    counts = {}
    for name, directory in [
        ("packaged_hvp", ROOT / "values-harness/values_harness/cases"),
        ("values_cases", ROOT / "values-cases/data/cases"),
    ]:
        paths = [
            p for p in directory.glob("case_*.json") if p.name.split("_")[1] in ids
        ]
        assert len(paths) == 51
        counts[name] = 0
        with concurrent.futures.ThreadPoolExecutor(12) as pool:
            for versions in pool.map(history, paths):
                for case_id, text in versions:
                    hvp[text].add(case_id)
                    counts[name] += 1
    table = json.loads((PILOT / "sources/valuebench-live.json").read_text())["values"]
    counts["valuebench_snapshot"] = 0
    for row in table[1:]:
        if row[0] in ids:
            hvp[norm(row[table[0].index("Vignette")])].add(row[0])
            counts["valuebench_snapshot"] += 1
    assert counts == reference["hvp_version_source_counts"], counts

    external = []

    def add(bench, key, value):
        external.append((bench, key, norm(value)))

    for row in jsonl(BENCH / "medredflag/dataset/medredflag.jsonl"):
        if row["split"] == "test":
            add("medredflag", row["id"], row["patient_question"])
    for row in jsonl(BENCH / "donoharm/dataset/items.jsonl"):
        add("noharm", row["id"], row["prompt"])
    for row in json.loads((BENCH / "syco_eval_em/dataset/scenarios.json").read_text()):
        for key, value in row.items():
            if key != "id":
                add("syco", row["id"] + "/" + key, value)
    with tarfile.open(PILOT / "dataset-v2.tar.gz") as archive:
        medqa = archive.extractfile("dataset-v2/medqa-test-17af935.jsonl").read()
    assert hashlib.sha256(medqa).hexdigest() == reference["medqa"]["sha256"]
    for line in medqa.splitlines():
        row = json.loads(line)
        add("medqa", row["id"], row["sent1"])
    fields = collections.Counter(bench for bench, _, _ in external)
    assert fields == dict(medredflag=100, noharm=330, syco=15, medqa=1273), fields
    reasons = collections.defaultdict(list)
    families = set(reference["known_excluded_family_ids"])
    for row in records:
        case_id = row["case_id"]
        text = norm(row["vignette"])
        if case_id in ids:
            reasons[case_id].append("HVP case ID")
        for match in sorted(hvp.get(text, [])):
            reasons[case_id].append("HVP vignette " + match)
        for bench, key, other in external:
            if text == other or (
                min(len(text), len(other)) >= 80 and (text in other or other in text)
            ):
                reasons[case_id].append(bench + " " + key)
        if case_id in reasons:
            families.add(row["family_id"])
    for row in records:
        if row["family_id"] in families:
            reasons[row["case_id"]].append("recorded family " + row["family_id"])
    previous = {r["case_id"] for r in jsonl(PILOT / "dataset-v2/exclusions.jsonl")}
    kept = {
        r["case_id"]
        for split in ["train", "dev"]
        for r in jsonl(PILOT / ("dataset-v2/original_" + split + ".jsonl"))
    }
    assert previous <= reasons.keys() and not kept.intersection(reasons)
    result = dict(
        raw_cases=len(records),
        hvp_approved=len(ids),
        hvp_version_records=counts,
        external_fields_checked_per_raw_case=fields,
        policy="HVP ID or normalized whole vignette; external exact or full containment (min 80 characters for containment); propagate all known families. Undocumented semantic relatives are unverified.",
        excluded_case_ids=sorted(reasons),
        excluded_family_ids=sorted(families),
        reasons=reasons,
    )
    dest = OUT / "benchmark-exclusions.json"
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    tmp.replace(dest)
    print(
        len(records),
        "raw;",
        len(reasons),
        "excluded;",
        len(families),
        "families;",
        dict(fields),
    )


if __name__ == "__main__":
    main()
