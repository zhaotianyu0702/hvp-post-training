"""Apply the user's pre-training V1 decision: 370 train / 20 development cases."""

import collections
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(os.environ.get("HVP_WORKSPACE", "workspace")).resolve()
PILOT = ROOT / "output/posttraining_pilot_2026-11-12"

root = PILOT
rows = [
    json.loads(line)
    for line in (root / "original_retained.jsonl").read_text().splitlines()
]
assert len(rows) == 390
families = collections.defaultdict(list)
for row in rows:
    families[row["family_id"]].append(row)
assert all(len({r["source"] for r in group}) == 1 for group in families.values())

dev_families = []
for source, quota in [("generated", 9), ("valuebench", 11)]:
    groups = sorted(
        [(k, v) for k, v in families.items() if v[0]["source"] == source],
        key=lambda item: hashlib.sha256(
            ("autonomy-v1-dev20-seed42:" + item[0]).encode()
        ).hexdigest(),
    )
    subsets = {0: []}
    for family, group in groups:
        for count, prior in list(subsets.items()):
            new_count = count + len(group)
            if new_count <= quota and new_count not in subsets:
                subsets[new_count] = prior + [family]
    dev_families.extend(subsets[quota])
dev_families = set(dev_families)
for row in rows:
    row["split"] = "dev" if row["family_id"] in dev_families else "train"
datasets = {
    split: [r for r in rows if r["split"] == split] for split in ["train", "dev"]
}
assert len(datasets["train"]) == 370 and len(datasets["dev"]) == 20
assert not ({r["family_id"] for r in datasets["train"]} & dev_families)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


(root / "original_retained.jsonl").write_text(
    "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
)
manifest_path = root / "manifest.json"
manifest = json.loads(manifest_path.read_text())
for split, data in datasets.items():
    path = root / ("original_" + split + ".jsonl")
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in data))
    manifest[split] = {
        "path": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
manifest["split_policy"] = "known_family_grouped_370_train_20_dev"
manifest["train_cases"] = 370
manifest["dev_cases"] = 20
manifest["split_seed"] = "autonomy-v1-dev20-seed42"
manifest["dev_source_counts"] = {"generated": 9, "valuebench": 11}
manifest["review_note"] = (
    "User-confirmed Dataset V1, revised before training: 370 original cases train, "
    "20 development cases (9 generated, 11 ValueBench; 17 known families), lowest dev normalized A/B loss "
    "selects the adapter. All 390 retained cases and targets are unchanged. Excludes 158 no-signal, "
    "10 held, 1 duplicate originals and all 155 rewrite drafts. This development set is for training "
    "selection, not independent final evaluation. Known families are disjoint; semantic family audit "
    "is incomplete and targets are agent-reviewed, not clinical gold."
)
manifest["version_policy"] = (
    "This is the latest user-authorized pre-training V1 split. Preserve the 390 "
    "retained originals, targets and this 370/20 split for the first run. Later dataset changes use a new version."
)
write_json(manifest_path, manifest)

summary_path = root / "review-summary.json"
summary = json.loads(summary_path.read_text())
summary["original_candidate_splits"] = {"train": 370, "dev": 20}
summary["split_method"] = (
    "Deterministic SHA-256 family ordering with exact source quotas, seed "
    "autonomy-v1-dev20-seed42; 9 generated + 11 ValueBench dev cases; known families kept together."
)
reviews = [
    json.loads(line)
    for line in (root / "per-case-review.jsonl").read_text().splitlines()
]
approved = {
    r["case_id"]
    for r in reviews
    if r["source"] == "valuebench" and r["original_status"] == "approved"
}
approved_splits = collections.Counter(
    r["split"] for r in rows if r["source"] == "valuebench" and r["case_id"] in approved
)
approved_splits["not_retained"] = 16
summary["valuebench_approved_51"]["candidate_splits"] = dict(approved_splits)
write_json(summary_path, summary)

stats_path = root / "token-lengths.json"
stats = json.loads(stats_path.read_text())
if "train" in stats.get("splits", {}) and stats["splits"]["train"]["cases"] == 390:
    stats["all_retained"] = stats.pop("splits")["train"]
stats["statistics_scope"] = (
    "All 390 retained originals, both orders; active split token totals need recomputation."
)
stats["active_split_sizes"] = {
    "train_cases": 370,
    "train_examples": 740,
    "dev_cases": 20,
    "dev_examples": 40,
}
stats["statistics_origin"] = (
    "Earlier exact tokenizer counts over unchanged originals; no invented per-split token totals or quantiles."
)
write_json(stats_path, stats)

check_path = root / "data-review/integration-check.json"
check = json.loads(check_path.read_text())
check.update(
    {
        "train": 370,
        "dev": 20,
        "train_only": False,
        "family_overlap": 0,
        "train_families": len(families) - len(dev_families),
        "dev_families": len(dev_families),
    }
)
write_json(check_path, check)
print(
    json.dumps(
        {
            "train": 370,
            "dev": 20,
            "dev_families": len(dev_families),
            "approved_valuebench_splits": dict(approved_splits),
        }
    )
)
