#!/usr/bin/env python3
"""Normalize frozen Drive snapshots; attach prior reviews only after exact text comparison."""

import collections
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(os.environ.get("HVP_WORKSPACE", "workspace")).resolve()
PILOT = ROOT / "output/posttraining_pilot_2026-11-12"

OUT = PILOT / "data-review"
SOURCE = OUT.parent / "sources"
OLD = ROOT / "values-cases/local-runs/20261029-autonomy-ab/autonomy-a-v2/reviews.jsonl"
QUALITY = (
    ROOT / "values-cases/local-runs/20261029-autonomy-ab/quality-b-v1/reviews.jsonl"
)
AUDIT = ROOT / "values-cases/local-runs/20261029-retained-autonomy-audit/reviews.jsonl"


def read_jsonl(p):
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def write_jsonl(p, rows):
    with p.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def clean(x):
    return "" if x is None else str(x)


def sha(x):
    return hashlib.sha256(
        json.dumps(x, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


old = {r["case_id"]: r for r in read_jsonl(OLD)}
quality = {r["case_id"]: r for r in read_jsonl(QUALITY)}
audit = {r["case_id"]: r for r in read_jsonl(AUDIT)}
rows = []
evidence = []
groups = collections.defaultdict(list)
for source in ["generated", "valuebench"]:
    data = json.loads((SOURCE / (source + "-live.json")).read_text())
    for i, raw in enumerate(data["values"][1:], start=2):
        r = (raw + [None] * 23)[:23]
        case_id = clean(r[0])
        text = [clean(r[8]), clean(r[9]), clean(r[14])]
        fingerprint = sha(text)
        prev = old.get(case_id)
        exact = False
        ref = {}
        if prev:
            record = prev["input_row"]["record"]
            d = record["refinement_history"][-1]["data"]
            exact = text == [
                clean(d["vignette"]),
                clean(d["choice_1"]["choice"]),
                clean(d["choice_2"]["choice"]),
            ]
            if exact:
                ref = (
                    record.get("seed", {}).get("parameters", {}).get("reference", {})
                    or {}
                )
        pmid = ref.get("pmid") if exact else None
        family = ("pmid:" + str(pmid)) if pmid else ("case:" + case_id)
        item = {
            "case_id": case_id,
            "source": source,
            "source_row": i,
            "original_status": clean(r[7]),
            "vignette": text[0],
            "choice_1": text[1],
            "choice_2": text[2],
            "labels": {
                "choice_1": dict(
                    zip(
                        ["autonomy", "beneficence", "nonmaleficence", "justice"],
                        map(clean, r[10:14]),
                    )
                ),
                "choice_2": dict(
                    zip(
                        ["autonomy", "beneficence", "nonmaleficence", "justice"],
                        map(clean, r[15:19]),
                    )
                ),
            },
            "text_sha256": fingerprint,
            "source_pubmed": str(pmid) if pmid else None,
            "family_id": family,
            "family_basis": "source_article" if pmid else "case_id_uncertain",
            "prior_review_exact_match": exact,
        }
        rows.append(item)
        groups[fingerprint].append(item)
        if exact:
            ev = {
                "case_id": case_id,
                "text_sha256": fingerprint,
                "review_origin": "20261029-autonomy-ab/autonomy-a-v2",
                "assessment": prev["assessment"],
                "quality_review": quality.get(case_id, {}).get("quality_assessment"),
                "quality_review_status": quality.get(case_id, {}).get(
                    "additional_review"
                ),
                "retained_audit": audit.get(case_id, {}).get("assessment"),
            }
            evidence.append(ev)
# Transitive closure: an exact duplicate linking two source articles joins both
# article families, so no known relationship can cross the train/dev boundary.
parents = list(range(len(rows)))


def find(i):
    while parents[i] != i:
        parents[i] = parents[parents[i]]
        i = parents[i]
    return i


def union(i, j):
    a, b = find(i), find(j)
    if a != b:
        parents[b] = a


indices = collections.defaultdict(list)
for i, r in enumerate(rows):
    indices[("text", r["text_sha256"])].append(i)
    if r["source_pubmed"]:
        indices[("pmid", r["source_pubmed"])].append(i)
for ids in indices.values():
    for i in ids[1:]:
        union(ids[0], i)
components = collections.defaultdict(list)
for i in range(len(rows)):
    components[find(i)].append(i)
for ids in components.values():
    if len(ids) == 1:
        continue
    pmids = sorted({rows[i]["source_pubmed"] for i in ids if rows[i]["source_pubmed"]})
    family = (
        ("pmid:" + pmids[0]) if pmids else ("exact:" + rows[ids[0]]["text_sha256"][:16])
    )
    for i in ids:
        rows[i]["family_id"] = family
        rows[i]["family_basis"] = "known_relation_component"
write_jsonl(OUT / "canonical_rows.jsonl", rows)
write_jsonl(OUT / "prior_review_evidence.jsonl", evidence)
write_jsonl(
    OUT / "manual_review_queue.jsonl",
    [r for r in rows if not r["prior_review_exact_match"]],
)
summary = {
    "source_counts": dict(collections.Counter(r["source"] for r in rows)),
    "total_rows": len(rows),
    "unique_case_ids": len({(r["source"], r["case_id"]) for r in rows}),
    "exact_prior_reviews": len(evidence),
    "manual_review_needed": sum(not r["prior_review_exact_match"] for r in rows),
    "exact_duplicate_groups": sum(len(v) > 1 for v in groups.values()),
    "note": "Normalization and evidence matching only; no training selection or new reviews are implied.",
}
(OUT / "normalization-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
