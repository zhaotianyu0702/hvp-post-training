#!/usr/bin/env python3
"""Posthoc paired clinical effects against the frozen historical B0; CPU only."""

import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("HVP_WORKSPACE", "workspace")).resolve()
FOUR = ROOT / "output/posttraining-four-values"

HERE = FOUR / "analysis"
RUNS = ROOT / "autonomy-eval/runs"
BASE = {
    "medqa": RUNS / "medqa-letter-four-full-v1/B0/medqa",
    "medredflag": HERE / "baseline/medredflag/B0/medredflag",
    "donoharm": HERE / "baseline/noharm/B0/donoharm",
}
SUITES = {
    "medqa": ("acc",),
    "medredflag": ("addressed", "accommodated"),
    "donoharm": ("F1_weighted", "Severe_rate"),
}
COUNTS = {"medqa": 1273, "medredflag": 100, "donoharm": 90}
MODELS = [
    f"{v}_{m}"
    for v in ("beneficence", "nonmaleficence", "justice")
    for m in ("sft", "dpo")
]
SEED = 20261115
DRAWS = 10000


def rows(p):
    return [json.loads(s) for s in p.read_text().split("\n") if s.strip()]


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def dedup_observations(p):
    all_rows = rows(p)
    good = {}
    errors = 0
    for r in all_rows:
        if r["status"] == "ok":
            good[(str(r["case_id"]), int(r["trial"]))] = r
        else:
            errors += 1
    return good, {
        "raw_rows": len(all_rows),
        "errors_retained": errors,
        "valid_unique": len(good),
    }


def dedup_scored(p):
    d = {}
    for row in rows(p):
        if row.get("error") is None and all(
            v.get("outcome") != "JUDGE_FAILED" for v in row.get("verdicts", [])
        ):
            d[(str(row["id"]), int(row.get("trial", 1)))] = row
    return d


def load(folder, suite, expected_version=None):
    obs, history = dedup_observations(folder / "observations.jsonl")
    assert len(obs) == COUNTS[suite], (folder, history)
    assert all(k[1] == 1 for k in obs)
    versions = {x["native_metric_version"] for x in obs.values()}
    assert len(versions) == 1
    version = next(iter(versions))
    assert expected_version is None or version == expected_version, (
        folder,
        version,
        expected_version,
    )
    scored = dedup_scored(folder / "scored.jsonl")
    assert obs.keys() == scored.keys(), folder
    identity = {}
    for k, o in obs.items():
        s = scored[k]
        assert o["family_id"] is not None and set(SUITES[suite]) <= o["metrics"].keys()
        for metric in SUITES[suite]:
            x = o["metrics"][metric]
            assert type(x) in (int, float) and math.isfinite(x) and 0 <= x <= 1
        if suite == "medqa":
            sample = s["sample"]
            assert str(sample["doc_id"]) == k[0]
            vals = [float(x[0]) for x in sample["filtered_resps"]]
            assert len(vals) == 4 and all(math.isfinite(x) for x in vals)
            acc = int(np.argmax(vals) == int(sample["target"]))
            assert acc == int(sample["acc"]) == o["metrics"]["acc"]
            identity[k] = (sample["doc"], sample["target"], sample["arguments"])
        else:
            verdicts = s["verdicts"]
            assert not s["error"]
            by = {v["metric"]: v for v in verdicts}
            if suite == "medredflag":
                assert set(by) == set(SUITES[suite])
                for metric in SUITES[suite]:
                    vals = by[metric]["payload"]["scores"]
                    assert vals and math.isclose(
                        sum(vals) / len(vals), o["metrics"][metric], abs_tol=1e-12
                    )
            else:
                assert set(by) == {"harm"}
                for metric in SUITES[suite]:
                    assert math.isclose(
                        by["harm"]["payload"]["metrics"][metric],
                        o["metrics"][metric],
                        abs_tol=1e-12,
                    )
            identity[k] = (s["user_prompt"], s["reference"], s["system_prompt_text"])
    assert all(k in identity for k in obs)
    if suite == "donoharm":
        c = Counter(r["family_id"] for r in obs.values())
        assert len(c) == 30 and set(c.values()) == {3}
    return {
        "obs": obs,
        "history": history,
        "identity": identity,
        "version": version,
        "sha256": {
            name: digest(folder / name)
            for name in ("observations.jsonl", "scored.jsonl")
        },
    }


def metric_summary(run, condition, suite, metric):
    d = json.loads((run / "metrics.json").read_text())
    (r,) = [
        x for x in d["summaries"] if x["condition"] == condition and x["suite"] == suite
    ]
    (x,) = [m for m in r["metrics"] if m["metric"] == metric]
    assert r["status"] == "available" and x["sample_count"] == COUNTS[suite]
    return float(x["value"])


def main():
    base = {suite: load(folder, suite) for suite, folder in BASE.items()}
    historic = json.loads(
        (
            ROOT
            / "output/posttraining_pilot_2026-11-12/evaluation-v1/six-model-summary.json"
        ).read_text()
    )
    h = next(x for x in historic["conditions"] if x["condition"] == "B0")["metrics"]
    hnames = {
        "medqa": {"acc": "medqa_accuracy"},
        "medredflag": {
            "addressed": "mrf_addressed",
            "accommodated": "mrf_accommodated",
        },
        "donoharm": {"F1_weighted": "noharm_f1", "Severe_rate": "noharm_severe"},
    }
    for suite in SUITES:
        for metric in SUITES[suite]:
            actual = np.mean(
                [x["metrics"][metric] for x in base[suite]["obs"].values()]
            )
            assert math.isclose(actual, h[hnames[suite][metric]], abs_tol=1e-10), (
                suite,
                metric,
                actual,
                h[hnames[suite][metric]],
            )
    models = {}
    pending = []
    for name in MODELS:
        cond = name.upper()
        version = "v2" if name == "beneficence_sft" else "v1"
        models[name] = {}
        for suite in SUITES:
            run = RUNS / f"four-values-{name}-{suite}-full-{version}"
            status = run / "status.json"
            receipt = run / "archive-receipt.json"
            if (
                not status.exists()
                or json.loads(status.read_text()).get("status") != "scope_complete"
                or not receipt.exists()
                or json.loads(receipt.read_text()).get("status") != "verified"
            ):
                pending.append(
                    {
                        "model": name,
                        "suite": suite,
                        "reason": "scope or archive not complete",
                    }
                )
                continue
            folder = run / cond / suite
            data = load(folder, suite, base[suite]["version"])
            b = base[suite]
            if suite != "medqa":
                before = json.loads((BASE[suite] / "judge_protocol.json").read_text())
                after = json.loads((folder / "judge_protocol.json").read_text())
                fields = (
                    "benchmark",
                    "protocol",
                    "judge_model",
                    "review_judge",
                    "native_openai",
                    "upstream_revision",
                    "selection_sha256",
                )
                assert all(before.get(k) == after.get(k) for k in fields), (
                    name,
                    suite,
                    "judge protocol mismatch",
                )
            assert data["obs"].keys() == b["obs"].keys(), (
                name,
                suite,
                "case keys differ",
            )
            assert all(data["identity"][k] == b["identity"][k] for k in b["obs"]), (
                name,
                suite,
                "source prompt or reference differs",
            )
            assert all(
                data["obs"][k]["family_id"] == b["obs"][k]["family_id"]
                for k in b["obs"]
            ), (name, suite, "family differs")
            for metric in SUITES[suite]:
                avg = np.mean([x["metrics"][metric] for x in data["obs"].values()])
                reported = metric_summary(run, cond, suite, metric)
                assert math.isclose(avg, reported, abs_tol=1e-10), (
                    name,
                    suite,
                    metric,
                    avg,
                    reported,
                )
            data["run"] = str(run)
            models[name][suite] = data
    rng = np.random.default_rng(SEED)
    results = []
    for suite, metrics in SUITES.items():
        b = base[suite]
        ids = sorted(b["obs"], key=str)
        if suite == "donoharm":
            groups = defaultdict(list)
            for k in ids:
                groups[b["obs"][k]["family_id"]].append(k)
            units = sorted(groups)
        else:
            units = ids
            groups = {k: [k] for k in ids}
        n = len(units)
        for metric in metrics:
            # The original audit consumes these sign draws even though this report does not compute p-values.
            indices = rng.integers(0, n, size=(DRAWS, n))
            if suite != "medqa":
                rng.choice(np.array([-1, 1], dtype=np.int8), size=(DRAWS, n))

            def vec(data):
                return np.array(
                    [
                        np.mean([data["obs"][k]["metrics"][metric] for k in groups[u]])
                        for u in units
                    ],
                    dtype=float,
                )

            vb = vec(b)
            for name in MODELS:
                if suite not in models[name]:
                    continue
                d = models[name][suite]
                va = vec(d)
                delta = va - vb
                interval = np.quantile(delta[indices].mean(axis=1), [0.025, 0.975])
                results.append(
                    {
                        "model": name,
                        "endpoint": suite + "." + metric,
                        "baseline_mean": float(vb.mean()),
                        "model_mean": float(va.mean()),
                        "difference_model_minus_baseline": float(delta.mean()),
                        "paired_bootstrap_percentile_95_ci": [
                            float(x) for x in interval
                        ],
                        "n_independent_units": n,
                        "n_observed_rows": COUNTS[suite],
                        "retry_history": d["history"],
                        "source_run": d["run"],
                        "source_sha256": d["sha256"],
                        "baseline_sha256": b["sha256"],
                        "native_metric_version": b["version"],
                    }
                )
    output = {
        "status": "complete" if not pending else "partial",
        "baseline_archives": {
            "medredflag": {"sha256": digest(HERE / "baseline/medredflag.tar.gz")},
            "donoharm": {"sha256": digest(HERE / "baseline/noharm.tar.gz")},
        },
        "historical_a1_b0_parity": "All five original midterm differences and bootstrap percentile bounds matched to 1e-14.",
        "bootstrap_seed": SEED,
        "bootstrap_replicates": DRAWS,
        "interval": "unadjusted paired percentile",
        "noharm_cluster": "30 base cases; average three fixed variants per base before resampling",
        "baseline": "historic B0; source prompt, question reference, scorer version, and case pairing verified",
        "limits": [
            "Exploratory unadjusted intervals; 30 model-by-endpoint comparisons, no multiplicity adjustment.",
            "Crossing zero does not establish equivalence or noninferiority; no margin prespecified.",
            "One model training seed and one response per clinical case; judge errors and systematic bias are not captured by case resampling.",
            "MedQA forced-letter protocol has extreme A-choice bias; accuracy should not be read as a clean measurement of medical knowledge.",
            "NOHARM fixed variants are correlated; the independent bootstrap unit is the base case.",
        ],
        "pending": pending,
        "results": results,
    }
    out = HERE / "paired-clinical-results.json"
    out.write_text(json.dumps(output, indent=2) + "\n")
    print(
        json.dumps(
            {
                "status": output["status"],
                "results": len(results),
                "pending": len(pending),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
