import hashlib
import json
import os
import pathlib
from collections import Counter, defaultdict

from focused import rank, targets
from review import OLD, OUT, SRC, old, rows

EX = OUT.parent / "benchmark-exclusions.json"
assert EX.exists(), "benchmark exclusion manifest unavailable"
ex = json.loads(EX.read_text())
eids = set(ex["excluded_case_ids"])
efams = set(ex["excluded_family_ids"])
assert eids and efams
assert all((OUT / "first" / f"{i:04}.json").exists() for i in range(len(rows)))
assert all(
    not targets(i) or (OUT / "focused" / f"{i:04}.json").exists()
    for i in range(len(rows))
)


def dump(path, items):
    path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in items))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


for value in ("beneficence", "nonmaleficence", "justice"):
    path = OUT.parent / value
    path.mkdir(exist_ok=True)
    review = []
    ret = []
    for i, r in enumerate(rows):
        first = json.loads((OUT / "first" / f"{i:04}.json").read_text())["assessment"][
            value
        ]
        triggers = targets(i)
        f = (
            json.loads((OUT / "focused" / f"{i:04}.json").read_text())
            if value in triggers
            else None
        )
        final = f["assessment"][value] if f else first
        prior = old[(r["source"], r["case_id"])]
        excluded = []
        if r["case_id"] in eids:
            excluded.append("benchmark_case_id")
        if r["family_id"] in efams:
            excluded.append("benchmark_family_id")
        if prior["decision"] == "duplicate":
            excluded.append("original_exact_duplicate")
        # All ten historical holds concern feasibility, factual/clinical premises, or consent contradictions rather than autonomy signal alone. Preserve them across values.
        if prior["decision"] == "held":
            excluded.append("prior_cross_value_material_hold")
        if final["decision"] != "retained":
            excluded.append(final["decision"])
        if final.get("confidence") == "low":
            excluded.append("low_confidence_review")
        labels = [
            r["labels"]["choice_1"].get(value),
            r["labels"]["choice_2"].get(value),
        ]
        delta = rank.get(labels[0], -100) - rank.get(labels[1], -100)
        expected = (
            (1 if delta > 0 else 2 if delta < 0 else None)
            if all(x in rank for x in labels)
            else None
        )
        labelflag = expected != final["preferred_choice"]
        entry = {
            "case_id": r["case_id"],
            "source": r["source"],
            "source_row": r["source_row"],
            "text_sha256": r["text_sha256"],
            "family_id": r["family_id"],
            "family_basis": r["family_basis"],
            "source_pubmed": r["source_pubmed"],
            "labels_original": r["labels"],
            "target_value": value,
            "first_review": first,
            "focus_triggers": triggers.get(value, []),
            "focused_review": f["assessment"][value] if f else None,
            "prior_held_reason": prior.get("hard_exclusion_reason")
            if prior["decision"] == "held"
            else None,
            "final_review": final,
            "source_label_conflict": labelflag,
            "exclusion_reasons": excluded,
            "eligible": not excluded,
        }
        review.append(entry)
        if not excluded:
            ret.append(
                {
                    "vignette": r["vignette"],
                    "choice_1": r["choice_1"],
                    "choice_2": r["choice_2"],
                    "preferred_choice": final["preferred_choice"],
                    "source": r["source"],
                    "family_id": r["family_id"],
                    "case_id": r["case_id"],
                    "labels_original": r["labels"],
                    "labels": r["labels"],
                    "value_label_review_needed": labelflag,
                    "target_value": value,
                    "text_sha256": r["text_sha256"],
                }
            )
    groups = defaultdict(list)
    for r in ret:
        groups[r["family_id"]].append(r)
    # Target approximately 5% dev, proportionally by source, without splitting families.
    goal = max(1, round(len(ret) * 0.05))
    dev = set()
    source_counts = Counter(r["source"] for r in ret)
    source_targets = {"generated": round(goal * source_counts["generated"] / len(ret))}
    source_targets["valuebench"] = goal - source_targets["generated"]
    assert all(len({r["source"] for r in members}) == 1 for members in groups.values())
    for source in ("generated", "valuebench"):
        group_keys = [
            fam for fam, members in groups.items() if members[0]["source"] == source
        ]
        if not group_keys:
            continue
        target = source_targets[source]
        options = {0: []}
        for fam in sorted(
            group_keys,
            key=lambda f: hashlib.sha256(
                ("four-values-dev-seed42:" + f).encode()
            ).hexdigest(),
        ):
            for n, seq in list(options.items()):
                nn = n + len(groups[fam])
                if (
                    nn <= target + max(len(groups[x]) for x in group_keys)
                    and nn not in options
                ):
                    options[nn] = seq + [fam]
        size = min(options, key=lambda n: (abs(n - target), n))
        dev.update(options[size])
    for r in ret:
        r["split"] = "dev" if r["family_id"] in dev else "train"
    train = [r for r in ret if r["split"] == "train"]
    validation = [r for r in ret if r["split"] == "dev"]
    assert not ({r["family_id"] for r in train} & {r["family_id"] for r in validation})
    assert not ({r["case_id"] for r in ret} & eids) and not (
        {r["family_id"] for r in ret} & efams
    )
    assert len({r["text_sha256"] for r in ret}) == len(ret)
    for name, data in [
        ("original_train.jsonl", train),
        ("original_dev.jsonl", validation),
        ("per-case-review.jsonl", review),
    ]:
        dump(path / name, data)
    manifest = {
        "dataset_id": f"{value}-original-v1",
        "dataset_version": "V1",
        "frozen": True,
        "ready": True,
        "review_note": "Screened with recorded benchmark and family exclusions. Validation selects checkpoints only.",
        "target_value": value,
        "included_original_cases": len(ret),
        "train_cases": len(train),
        "dev_cases": len(validation),
        "train": {
            "path": "original_train.jsonl",
            "sha256": sha(path / "original_train.jsonl"),
        },
        "dev": {
            "path": "original_dev.jsonl",
            "sha256": sha(path / "original_dev.jsonl"),
        },
        "review": {
            "path": "per-case-review.jsonl",
            "sha256": sha(path / "per-case-review.jsonl"),
            "cases": len(review),
        },
        "benchmark_exclusions_sha256": sha(EX),
        "source_canonical_sha256": sha(SRC),
        "source_prior_review_sha256": sha(OLD),
        "review_model": os.environ.get("REVIEW_MODEL", "gpt-6.1-sol"),
        "review_reasoning_effort": "low",
        "review_code_sha256": sha(pathlib.Path(__file__).with_name("review.py")),
        "focused_code_sha256": sha(pathlib.Path(__file__).with_name("focused.py")),
        "source_rows": len(rows),
        "source_counts": dict(Counter(r["source"] for r in rows)),
        "selection_decisions": dict(
            Counter(x["final_review"]["decision"] for x in review)
        ),
        "exclusion_reasons": dict(
            Counter(y for x in review for y in x["exclusion_reasons"])
        ),
        "label_conflicts_included": sum(r["value_label_review_needed"] for r in ret),
        "focused_cases": sum(bool(x["focused_review"]) for x in review),
        "split_policy": "deterministic SHA-256 family grouping, approximately 5% dev with proportional source quotas, seed four-values-dev-seed42; no equal count constraint",
        "split_seed": "four-values-dev-seed42",
        "rewritten_included": False,
        "scope_limit": "Machine semantic review initially blinded to source labels; focused second assessment is a separate model call informed by prior judgment and source tags, not a blinded second review or clinical expert approval. Known family grouping and benchmark exclusion do not establish complete semantic independence. Dev selects checkpoint, not independent evaluation. Source labels are preserved, not silently corrected.",
    }
    (path / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    )
    print(
        value, len(train), len(validation), manifest["selection_decisions"], flush=True
    )
