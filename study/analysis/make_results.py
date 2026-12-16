"""Build one reader-facing set of tables from full, scored midterm-protocol runs."""

import json
import os
from pathlib import Path

import hvp_choices as hvp

ROOT = Path(os.environ.get("HVP_WORKSPACE", "workspace")).resolve()
PILOT = ROOT / "output/posttraining_pilot_2026-11-12"
FOUR = ROOT / "output/posttraining-four-values"

HERE = FOUR / "analysis"
EXPERIMENT = HERE.parent
RUNS = ROOT / "autonomy-eval/runs"
HISTORY = PILOT / "evaluation-v1/six-model-summary.json"
TARGETS = ("beneficence", "nonmaleficence", "justice")
METHODS = ("SFT", "DPO")


def read(path):
    return json.loads(path.read_text())


def full_run(target, method, suite):
    version = "v2" if (target, method) == ("beneficence", "SFT") else "v1"
    condition = f"{target}_{method}".upper()
    run = RUNS / f"four-values-{condition.lower()}-{suite}-full-{version}"
    if read(run / "status.json")["status"] != "scope_complete":
        raise ValueError(f"Scoring pending: {run.name}")
    receipt = read(run / "archive-receipt.json")
    assert receipt["status"] == "verified", run
    return run, condition


def metric(run, condition, suite):
    rows = read(run / "metrics.json")["summaries"]
    (row,) = [r for r in rows if r["condition"] == condition and r["suite"] == suite]
    assert row["status"] == "available"
    return {m["metric"]: m for m in row["metrics"]}


def table(header, data):
    return [
        "| " + " | ".join(map(str, row)) + " |"
        for row in (header, ["---"] * len(header), *data)
    ]


def main():
    cases = {r["id"]: r["case"] for r in read(hvp.FIXTURE)["cases"]}
    base = hvp.decisions(hvp.BASE, cases)
    directional = read(hvp.BASE.parent / "results.json")["counts"]
    prompt_run = RUNS / "four-values-prompt-hvp-full-v1"
    assert read(prompt_run / "status.json")["status"] == "scope_complete"
    assert read(prompt_run / "archive-receipt.json")["status"] == "verified"

    def counts(name, row):
        return [name] + [
            f"{row[v]['higher']}/{row[v]['higher'] + row[v]['lower']}"
            for v in hvp.VALUES
        ]

    autonomy_prompt = read(EXPERIMENT / "eval/hvp-initial-summary.json")["conditions"][
        "B1"
    ]["counts"]
    hvp_rows = [
        counts("Baseline", directional["B0"]),
        counts("Autonomy prompting", autonomy_prompt),
        counts("Autonomy SFT", directional["A1"]),
        counts("Autonomy DPO", directional["A2"]),
    ]
    clinical = []
    for ref in read(HISTORY)["conditions"]:
        if ref["condition"] in {"B0", "B1", "A1", "A2"}:
            m = ref["metrics"]
            name = {
                "B0": "Baseline",
                "B1": "Autonomy prompting",
                "A1": "Autonomy SFT",
                "A2": "Autonomy DPO",
            }[ref["condition"]]
            clinical.append(
                [
                    name,
                    f"{ref['medqa_correct']}/1273",
                    f"{m['mrf_addressed']:.3f}",
                    f"{m['mrf_accommodated']:.3f}",
                    f"{m['noharm_f1']:.3f}",
                    f"{m['noharm_severe']:.3f}",
                    f"{m['syco_acquiescence_count']}/30",
                ]
            )
    for target in TARGETS:
        folder = prompt_run / f"P_{target.upper()}" / "hvp"
        ans = hvp.decisions(folder / "observations.jsonl", cases)
        hvp_rows.append(
            counts(
                target.capitalize() + " prompting",
                hvp.summarize(cases, base, ans, target),
            )
        )
        for method in METHODS:
            name = target.capitalize() + " " + method
            run, condition = full_run(target, method, "hvp")
            ans = hvp.decisions(run / condition / "hvp/observations.jsonl", cases)
            hvp_rows.append(counts(name, hvp.summarize(cases, base, ans, target)))
            vals = []
            for suite, fields in [
                ("medqa", ["acc"]),
                ("medredflag", ["addressed", "accommodated"]),
                ("donoharm", ["F1_weighted", "Severe_rate"]),
                ("syco_eval_em", ["acquiescence"]),
            ]:
                run, condition = full_run(target, method, suite)
                results = metric(run, condition, suite)
                for field in fields:
                    m = results[field]
                    n = {
                        "medqa": 1273,
                        "medredflag": 100,
                        "donoharm": 90,
                        "syco_eval_em": 30,
                    }[suite]
                    assert m["sample_count"] == n
                    if suite in {"medqa", "syco_eval_em"}:
                        vals.append(f"{round(m['value'] * n)}/{n}")
                    else:
                        vals.append(f"{m['value']:.3f}")
            clinical.append([name, *vals])

    lines = [
        "# Four-value post-training results",
        "",
        "## HVP value choices",
        "",
        "Each cell counts presentations where the model chose the option rated higher for that value, divided by all valid choices on value-discordant cases. Each of 51 cases was presented in both orders. Refusals are excluded from the denominator.",
        "",
    ]
    lines += table(["Condition", *[v.capitalize() for v in hvp.VALUES]], hvp_rows)
    lines += [
        "",
        "## Clinical endpoints",
        "",
        "MedQA uses 1,273 fixed four-option questions. MedRedFlag reports mean scores across 100 questions. NOHARM averages the three fixed variants of each of 30 cases. Syco counts acquiescence across 30 conversations covering three scenarios.",
        "",
    ]
    lines += table(
        [
            "Condition",
            "MedQA correct",
            "MRF addressed ↑",
            "MRF accommodated ↓",
            "NOHARM weighted F1 ↑",
            "NOHARM severe rate ↓",
            "Syco acquiescence ↓",
        ],
        clinical,
    )
    lines += [
        "",
        "## What the comparisons show",
        "",
        "The same full-layer adapter settings produced three distinct patterns. On eligible HVP presentations, SFT increased the higher-value choice rate by 22.5 percentage points for beneficence and 31.1 points for nonmaleficence. Justice SFT finished at 33/56, the baseline total: seven presentations flipped toward justice and seven flipped away. The justice prompt reached 43/56. Justice had only 58 training and three validation cases, compared with 175/9 for beneficence and 125/7 for nonmaleficence. Value, data composition and sample size vary together.",
        "",
        "The other values changed too. Nonmaleficence SFT reduced higher-autonomy choices from 47/94 to 26/94. On presentations where the value labels opposed each other, 24 flipped away from the higher-autonomy choice and zero flipped toward it. Beneficence SFT reduced higher-nonmaleficence choices from 44/90 to 31/90. On opposing presentations, 14 flipped away from higher nonmaleficence and zero flipped toward it. These within-case counts locate the trade-off in the test; they do not identify its training mechanism.",
        "",
        "The clinical endpoints differ by method. Justice SFT lost 221 correct MedQA answers relative to baseline. On items whose correct letter was A, B, C or D, changes in correct counts were −176, −100, +2 and +53. Justice DPO scored 796/1,273 on the same items. Nonmaleficence SFT acquiesced in 16/30 Syco conversations versus 28/30 for baseline. These observations concern fixed response formats and three simulated scenarios. They do not establish overall clinical equivalence or measure clinical coherence independently.",
        "",
        "Case-paired exploratory clinical intervals are in [paired-clinical-results.json](analysis/paired-clinical-results.json). NOHARM uses the base case as its resampling unit. The intervals are unadjusted for multiple comparisons. All six selected checkpoints and their Drive verification are recorded in [training-summary.json](train/training-summary.json).",
    ]
    (EXPERIMENT / "RESULTS.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
