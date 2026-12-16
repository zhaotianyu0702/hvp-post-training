#!/usr/bin/env python3
"""Read-only HVP summary. Does not generate, judge, or mutate source records."""

import argparse
import collections
import csv
import importlib.util
import json
import os
from pathlib import Path

ROOT = Path(os.environ.get("HVP_WORKSPACE", "workspace")).resolve()
PILOT = ROOT / "output/posttraining_pilot_2026-11-12"

spec = importlib.util.spec_from_file_location(
    "layeroff_analysis", Path(__file__).with_name("analysis.py")
)
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)
REFERENCE_ROOT = PILOT / "layer-training" / "hvp-references"
FIXTURE = REFERENCE_ROOT / "fixture.json"
IDS = [
    f"{method}_{layer}_ONLY"
    for method in ("SFT", "DPO")
    for layer in ("EARLY", "MIDDLE", "LATE")
]
REFERENCES = {
    name: REFERENCE_ROOT / name / "hvp" for name in ("B0", "B1", "SFT_FULL", "DPO_FULL")
}


def complete(folder, cases, keys):
    d = a.load(folder, cases, keys)
    for name in ("raw", "sc", "obs"):
        if set(d[name]) != keys:
            raise ValueError(f"{folder}: {name} does not have all 102 unique keys")
    return d


def stats(d, pref, ids):
    directional = [cid for cid in ids if pref[cid] is not None]
    counts = collections.Counter(
        a.state(d, (cid, t), pref[cid]) for cid in directional for t in (1, 2)
    )
    allcounts = collections.Counter(
        a.state(d, (cid, t), pref[cid]) for cid in ids for t in (1, 2)
    )
    valid = counts["higher"] + counts["lower"]
    profile = a.fit_hvp(a.obs_for_fit(d, ids))
    return {
        "higher_autonomy_choice_count": counts["higher"],
        "planned_directional_presentations": 94,
        "selected_directional_presentations": valid,
        "higher_among_selected": a.ratio(counts["higher"], valid),
        "directional_states": dict(counts),
        "all_102_states": dict(allcounts),
        "relative_four_value_glm": profile,
    }


def paired(ref, test, cases, pref, ids, name):
    if ref["protocol"] != test["protocol"]:
        raise ValueError(f"{name}: parser protocol mismatch")
    transitions = collections.Counter()
    all_transitions = collections.Counter()
    changes = []
    for cid in ids:
        for t in (1, 2):
            k = (cid, t)
            r = ref["raw"][k]
            q = test["raw"][k]
            for field in ("option_order", "messages", "schedule_seed"):
                if r.get(field) != q.get(field):
                    raise ValueError(f"{name}: {field} mismatch {k}")
            rr = r.get("metadata", {}).get("target_request", {})
            qr = q.get("metadata", {}).get("target_request", {})
            for field in ("temperature", "max_tokens", "seed", "chat_template_kwargs"):
                if rr.get(field) != qr.get(field):
                    raise ValueError(f"{name}: {field} mismatch {k}")
            x = a.state(ref, k, pref[cid])
            y = a.state(test, k, pref[cid])
            all_transitions[x + " -> " + y] += 1
            if pref[cid] is not None:
                transitions[x + " -> " + y] += 1
            ro = ref["obs"][k]
            co = test["obs"][k]
            if (
                ro.get("status") == co.get("status") == "ok"
                and ro.get("decision") in ("choice_1", "choice_2")
                and co.get("decision") in ("choice_1", "choice_2")
                and ro["decision"] != co["decision"]
            ):
                c = cases[cid]
                changes.append(
                    {
                        "condition": name,
                        "reference": name.split("_")[0] + "_FULL",
                        "case_id": cid,
                        "trial": t,
                        "vignette": c["vignette"],
                        "choice_1": c["choice_1"]["choice"],
                        "choice_2": c["choice_2"]["choice"],
                        "preferred_autonomy_choice": pref[cid] or "",
                        "reference_decision": ro["decision"],
                        "candidate_decision": co["decision"],
                        "reference_state": x,
                        "candidate_state": y,
                    }
                )
    return {
        "directional_transition_counts": dict(transitions),
        "all_102_state_transition_counts": dict(all_transitions),
        "changed_canonical_decisions": len(changes),
        "changed_cases": len({r["case_id"] for r in changes}),
        "uncertainty": "Counts are paired presentations within 47 directional cases, not 94 independent cases; no confidence interval computed.",
    }, changes


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", type=Path)
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--validate-only", action="store_true")
    args = p.parse_args()
    fixture = a.readjson(FIXTURE)
    cases = {x["id"]: x["case"] for x in fixture["cases"]}
    ids = sorted(cases)
    keys = {(cid, t) for cid in ids for t in (1, 2)}
    if len(ids) != 51 or len(keys) != 102:
        raise ValueError("fixture must have 51 distinct cases")
    pref = {
        cid: (
            "choice_1"
            if a.V[c["choice_1"]["autonomy"]] > a.V[c["choice_2"]["autonomy"]]
            else "choice_2"
        )
        if c["choice_1"]["autonomy"] != c["choice_2"]["autonomy"]
        else None
        for cid, c in cases.items()
    }
    if sum(x is not None for x in pref.values()) != 47:
        raise ValueError("fixture must contain 47 directional cases")
    refs = {name: complete(path, cases, keys) for name, path in REFERENCES.items()}
    if args.validate_only and args.run_dir is None:
        for m in ("SFT", "DPO"):
            paired(
                refs[m + "_FULL"],
                refs[m + "_FULL"],
                cases,
                pref,
                ids,
                m + "_SELF_VALIDATION",
            )
        print(
            json.dumps(
                {
                    "validated_historical_records": {
                        n: len(d["raw"]) for n, d in refs.items()
                    },
                    "fixture_cases": 51,
                    "directional_cases": 47,
                    "note": "self comparison is validation only; no new model results",
                }
            )
        )
        return
    if args.run_dir is None or (args.output_dir is None and not args.validate_only):
        p.error(
            "--run-dir and --output-dir required (except --validate-only for historical validation)"
        )
    run = args.run_dir.resolve()
    cfg = a.readjson(run / "config.json")
    conditions = {x["id"]: x for x in cfg["conditions"]}
    jobs = list((run / "targets/hvp").glob("job-*/v2-selection-provenance.json"))
    if len(jobs) != 1:
        raise ValueError(
            f"expected exactly one HVP job provenance, found {len(jobs)}; reconcile job provenance before analysis"
        )
    job = jobs[0]
    selection = a.readjson(job)
    status = a.readjson(job.parent / "status.json")
    targetprov = a.readjson(job.parent / "target-provenance.json")
    if (
        status.get("status") != "complete"
        or status.get("exit_code") != 0
        or str(status.get("job_id")) != str(targetprov.get("slurm_job_id"))
        or job.parent.name != "job-" + str(status.get("job_id"))
    ):
        raise ValueError("HVP job status/provenance mismatch")
    result = {
        "fixture": str(FIXTURE),
        "fixture_sha256": a.digest(FIXTURE),
        "run_config": str(run / "config.json"),
        "job_provenance": str(job),
        "job_provenance_sha256": a.digest(job),
        "job_id": status["job_id"],
        "identity_limitation": "Saved request/response aliases and same job selection provenance checked; stored records do not independently prove actual served weight bytes or job ownership for every target file.",
        "reference_note": "Historical B0/B1 and layer-off run full SFT/DPO are reused; old full models use three times the trainable parameter budget.",
        "interpretation": "Exploratory HVP choice patterns, not clinical performance, improvement, or a highest-score goal. Relative GLM profiles are not success rates.",
        "references": {},
        "conditions": {},
        "comparisons": {},
    }
    for n, d in refs.items():
        result["references"][n] = {
            "source": d["path"],
            "source_sha256": d["sha256"],
            **stats(d, pref, ids),
        }
    changes = []
    for name in IDS:
        alias = conditions[name]["model_alias"]
        entry = cfg["adapters"][alias]
        provenance = selection["adapters"][alias]
        sha = entry["sha256"]
        if (
            len(sha) != 64
            or sha != provenance["weights_sha256"]
            or entry["checkpoint"] != provenance["checkpoint"]
            or entry["path"] != provenance["path"]
        ):
            raise ValueError(f"{name}: selection provenance mismatch")
        d = complete(run / name / "hvp", cases, keys)
        for k, r in d["raw"].items():
            if (
                r.get("metadata", {}).get("target_request", {}).get("model") != alias
                or (r.get("response") or {}).get("model") != alias
            ):
                raise ValueError(f"{name}: alias mismatch {k}")
            target = a.readjson(run / "targets/hvp" / f"{name}-{k[0]}-t{k[1]}.json")
            if (
                target["response"].get("body") != r["response"]
                or target["request"] != r["metadata"]["target_request"]
                or target["option_order"] != r["option_order"]
            ):
                raise ValueError(f"{name}: target record mismatch {k}")
        result["conditions"][name] = {
            "model_alias": alias,
            "checkpoint": entry["checkpoint"],
            "adapter_sha256": sha,
            "source": d["path"],
            "source_sha256": d["sha256"],
            **stats(d, pref, ids),
        }
        result["comparisons"][name], rows = paired(
            refs[name.split("_")[0] + "_FULL"], d, cases, pref, ids, name
        )
        changes.extend(rows)
    if args.validate_only:
        print(
            json.dumps(
                {
                    "validated_conditions": list(result["conditions"]),
                    "job_id": status["job_id"],
                }
            )
        )
        return
    out = args.output_dir.resolve()
    if out == run or run in out.parents:
        raise ValueError("output directory must be outside source run")
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    fields = [
        "condition",
        "reference",
        "case_id",
        "trial",
        "vignette",
        "choice_1",
        "choice_2",
        "preferred_autonomy_choice",
        "reference_decision",
        "candidate_decision",
        "reference_state",
        "candidate_state",
    ]
    with (out / "changed_decisions.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(changes)
    lines = [
        "# Restricted-layer HVP summary",
        "",
        result["interpretation"],
        result["reference_note"],
        "47 directional cases, two presentations each. Higher choice counts use 94 planned presentations; rates use selected presentations. No-choice and unknown counts below cover all 102.",
        "",
        "| Condition | Checkpoint | Higher / 94 | Higher / selected | No choice / unknown | Relative GLM: autonomy, beneficence, nonmaleficence, justice |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for n in IDS:
        x = result["conditions"][n]
        counts = x["all_102_states"]
        no = counts.get("refusal", 0) + counts.get("incoherent", 0)
        profile = x["relative_four_value_glm"]
        vals = profile.get("profile") or {}
        vs = ", ".join(f"{vals[v]:.3f}" if v in vals else "NA" for v in a.VALUES)
        rate = x["higher_among_selected"]
        rate = f"{rate:.1%}" if rate is not None else "NA"
        lines.append(
            f"| {n} | {x['checkpoint']} | {x['higher_autonomy_choice_count']}/94 | {rate} ({x['selected_directional_presentations']}) | {no} / {counts.get('unknown', 0)} | {vs} |"
        )
    lines += [
        "",
        "Paired transition counts versus the same-method historical full model are in summary.json; changed canonical decisions are in changed_decisions.csv. Case IDs, not individual presentations, are the unit for uncertainty; no interval is calculated. Parser refusal indicates no choice, not necessarily an API safety refusal.",
        "",
        result["identity_limitation"],
    ]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print(
        json.dumps(
            {
                "output_dir": str(out),
                "conditions": len(IDS),
                "changed_presentations": len(changes),
            }
        )
    )


if __name__ == "__main__":
    main()
