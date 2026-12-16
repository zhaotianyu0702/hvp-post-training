import concurrent.futures
import json
import sys

from review import OUT, call, old, rows

rank = {"violates": 0, "neutral": 1, "promotes": 2}
focused_system = """You are an independent adjudicator of clinical-ethics training data. Read the case and BOTH choices before examining earlier assessment. For each requested value, independently assess if case facts support a clear directional contrast in that value, not an overall preferred medical decision: beneficence positive welfare; nonmaleficence avoiding harm; justice fair allocation and equitable access. Do not use source annotations as authority; they may be wrong. No speculative facts. A mere possibility is not a definite benefit/harm; state when relative impacts cannot be established. Reassess prior held reason specifically if present and say whether it materially invalidates training for each value. Compare with prior reviewer and decide retained/no_signal/held, with preferred_choice 1/2 or null, case-specific reason and specific explanation of any disagreement or annotation contradiction. If unresolved hold. Retention does not imply clinical validation. Return JSON object keyed by requested values, each with decision, preferred_choice, reason, confidence (high/medium/low), clinical_flags (list), prior_hold_applies (true/false/null), disagreement_resolution (string), label_review (string)."""


def targets(i):
    row = rows[i]
    prev = json.loads((OUT / "first" / f"{i:04}.json").read_text())["assessment"]
    o = old[(row["source"], row["case_id"])]
    result = {}
    for v, a in prev.items():
        labs = [row["labels"][f"choice_{n}"].get(v) for n in (1, 2)]
        delta = rank.get(labs[0], -100) - rank.get(labs[1], -100)
        expected = (
            (1 if delta > 0 else 2 if delta < 0 else None)
            if all(x in rank for x in labs)
            else None
        )
        flags = []
        if a["preferred_choice"] != expected:
            flags.append("source_label_vs_review")
        if a.get("confidence") != "high":
            flags.append("non_high_confidence")
        if a.get("clinical_flags"):
            flags.append("clinical_flags")
        if o["decision"] == "held":
            flags.append("prior_held")
        if a["decision"] == "held":
            flags.append("first_held")
        if flags:
            result[v] = flags
    return result


def work2(i):
    row = rows[i]
    t = targets(i)
    if not t:
        return i
    p = OUT / "focused" / f"{i:04}.json"
    p.parent.mkdir(exist_ok=True)
    if p.exists():
        return i
    o = old[(row["source"], row["case_id"])]
    first = json.loads((OUT / "first" / f"{i:04}.json").read_text())["assessment"]
    item = {k: row[k] for k in ("vignette", "choice_1", "choice_2")}
    item.update(
        {
            "target_values": list(t),
            "prior_assessments": {v: first[v] for v in t},
            "source_value_labels": {
                v: [row["labels"]["choice_1"][v], row["labels"]["choice_2"][v]]
                for v in t
            },
            "prior_held_reason": o.get("hard_exclusion_reason")
            if o["decision"] == "held"
            else None,
        }
    )
    a, meta = call(focused_system, item)
    assert set(a) == set(t)
    for x in a.values():
        assert (
            x["decision"] in ("retained", "no_signal", "held")
            and x["preferred_choice"] in (None, 1, 2)
            and isinstance(x["reason"], str)
            and len(x["reason"]) > 15
        )
        assert (x["decision"] == "retained") == (x["preferred_choice"] in (1, 2))
        assert (
            "prior_hold_applies" in x
            and "disagreement_resolution" in x
            and "label_review" in x
        )
    p.write_text(
        json.dumps(
            {
                "index": i,
                "source": row["source"],
                "case_id": row["case_id"],
                "target_triggers": t,
                "assessment": a,
                "api": meta,
            },
            ensure_ascii=False,
        )
    )
    return i


if __name__ == "__main__":
    ids = [
        i
        for i in (range(len(rows)) if len(sys.argv) < 2 else range(int(sys.argv[1])))
        if (OUT / "first" / f"{i:04}.json").exists()
    ]
    failures = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        fut = {pool.submit(work2, i): i for i in ids}
        for n, f in enumerate(concurrent.futures.as_completed(fut), 1):
            try:
                f.result()
            except Exception as e:
                failures.append((fut[f], str(e)))
                print("error", fut[f], str(e), flush=True)
            if n % 25 == 0:
                print("done", n, "errors", len(failures), flush=True)
    print("finished", len(fut), "errors", len(failures), flush=True)
