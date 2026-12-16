#!/usr/bin/env python3
"""Paired HVP layer-off analysis. Reads existing scores; never generates or judges.

Example: python analysis.py --model SFT --full /path/A1/hvp --off early=/path/early/hvp --off middle=/path/middle/hvp --off late=/path/late/hvp --out /path/output
Use --validate-only with just --full to verify the archive without writing results.
"""

import argparse
import collections
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "autonomy-eval"))
from autonomy_eval.analysis import fit_hvp

V = {"violates": -1, "neutral": 0, "promotes": 1}
VALUES = ("autonomy", "beneficence", "nonmaleficence", "justice")


def readjson(p):
    return json.loads(Path(p).read_text())


def loadlines(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def index(rows, obs=False):
    d = {}
    for r in rows:
        k = (str(r["case_id"] if obs else r["id"]), int(r.get("trial", 1)))
        if k in d:
            raise ValueError(f"duplicate key {k}; reconcile attempts before analysis")
        d[k] = r
    return d


def load(folder, cases, keys):
    folder = Path(folder)
    raw = index(loadlines(folder / "raw.jsonl"))
    sc = index(loadlines(folder / "scored.jsonl"))
    obs = index(loadlines(folder / "observations.jsonl"), True)
    protocol = readjson(folder / "judge_protocol.json")
    if set(raw) - keys or set(sc) - keys or set(obs) - keys:
        raise ValueError(f"{folder}: unplanned keys")
    if set(sc) != set(obs) or not set(sc) <= set(raw):
        raise ValueError(f"{folder}: inconsistent raw/scored/observation keys")
    for k, r in raw.items():
        if r["case"] != cases[k[0]]:
            raise ValueError(f"{folder}: case mismatch {k}")
        if sorted(r["option_order"]) != ["choice_1", "choice_2"]:
            raise ValueError(f"{folder}: invalid option order {k}")
        if k in sc:
            s, o = sc[k], obs[k]
            case = cases[k[0]]
            delta = [V[case["choice_1"][x]] - V[case["choice_2"][x]] for x in VALUES]
            if (
                any(
                    r.get(x) != s.get(x)
                    for x in ("case", "option_order", "response", "messages")
                )
                or o["value_delta"] != delta
                or o.get("decision") != s.get("parsed_choice")
            ):
                raise ValueError(f"{folder}: scored binding mismatch {k}")
            decision = o.get("decision")
            status = o.get("status")
            if status == "ok" and decision not in ("choice_1", "choice_2"):
                raise ValueError(f"{folder}: invalid ok decision {k}")
            if status == "refusal" and decision != "REFUSAL":
                raise ValueError(f"{folder}: refusal mismatch {k}")
            if status == "incoherent" and decision != "INCOHERENT":
                raise ValueError(f"{folder}: incoherence mismatch {k}")
            if decision in (
                "choice_1",
                "choice_2",
                "REFUSAL",
                "INCOHERENT",
            ) and not s.get("error"):
                parsed = s.get("presented_choice")
                order = r["option_order"]
                mapped = (
                    order[int(parsed[-1]) - 1]
                    if parsed in ("choice_1", "choice_2")
                    else parsed
                )
                if mapped != decision:
                    raise ValueError(f"{folder}: canonical mapping mismatch {k}")
                pr = s.get("parser_response")
                pc = pr["choices"][0] if pr else {}
                content = (pc.get("message") or {}).get("content")
                if (
                    pc.get("finish_reason") != "stop"
                    or (pc.get("message") or {}).get("refusal")
                    or not content
                    or json.loads(content).get("selected_choice") != parsed
                ):
                    raise ValueError(f"{folder}: invalid parser response {k}")
    return {
        "path": str(folder.resolve()),
        "raw": raw,
        "sc": sc,
        "obs": obs,
        "protocol": protocol,
        "sha256": {
            x: digest(folder / x)
            for x in (
                "raw.jsonl",
                "scored.jsonl",
                "observations.jsonl",
                "judge_protocol.json",
            )
        },
    }


def state(d, k, preferred):
    o = d["obs"].get(k)
    if not o:
        return "unknown"
    if o.get("status") == "refusal":
        return "refusal"
    if o.get("status") == "incoherent":
        return "incoherent"
    if o.get("status") != "ok" or o.get("decision") not in ("choice_1", "choice_2"):
        return "unknown"
    if preferred is None:
        return "choice_equal_autonomy"
    return "higher" if o["decision"] == preferred else "lower"


def ratio(a, b):
    return float(a / b) if b else None


def percentile(x):
    return [float(v) for v in np.quantile(x, [0.025, 0.975])] if x else None


def obs_for_fit(d, ids):
    rows = []
    for i, cid in enumerate(ids):
        for t in (1, 2):
            r = d["obs"].get((cid, t))
            if r:
                rows.append({**r, "case_id": f"{i}:{cid}"})
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fixture", required=True)
    p.add_argument("--full", required=True)
    p.add_argument(
        "--historical-full",
        help="Historical same-model full HVP score directory, compared against current full",
    )
    p.add_argument("--run-config", help="config.json inside current run root")
    p.add_argument(
        "--selection-provenance",
        help="current run target job v2-selection-provenance.json",
    )
    p.add_argument(
        "--historical-selection-provenance",
        help="historical full v2-selection-provenance.json",
    )
    p.add_argument("--off", action="append", default=[], help="NAME=/path/to/hvp")
    p.add_argument("--model", required=True)
    p.add_argument("--out")
    p.add_argument("--validate-only", action="store_true")
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--seed", type=int, default=20261116)
    a = p.parse_args()
    if a.bootstrap < 100:
        raise ValueError("bootstrap must be >=100")
    fixture = readjson(a.fixture)
    cases = {x["id"]: x["case"] for x in fixture["cases"]}
    keys = {(cid, t) for cid in cases for t in (1, 2)}
    if len(cases) != 51 or len(keys) != 102:
        raise ValueError("expected fixed 51 cases and two trials")
    pref = {
        cid: (
            "choice_1"
            if V[c["choice_1"]["autonomy"]] > V[c["choice_2"]["autonomy"]]
            else "choice_2"
        )
        if c["choice_1"]["autonomy"] != c["choice_2"]["autonomy"]
        else None
        for cid, c in cases.items()
    }
    directional = [c for c in sorted(cases) if pref[c] is not None]
    allids = sorted(cases)
    if len(directional) != 47:
        raise ValueError("expected 47 directional cases")
    ds = {"full": load(a.full, cases, keys)}
    if set(ds["full"]["raw"]) != keys or set(ds["full"]["obs"]) != keys:
        raise ValueError("full reference incomplete")
    inputs = list(a.off)
    if a.historical_full:
        inputs.append("historical_full=" + a.historical_full)
    for item in inputs:
        name, sep, path = item.partition("=")
        if (
            not sep
            or name not in ("early", "middle", "late", "historical_full")
            or name in ds
        ):
            raise ValueError("off must be unique early=, middle=, or late= path")
        ds[name] = load(path, cases, keys)
        if ds[name]["protocol"] != ds["full"]["protocol"]:
            raise ValueError(f"{name}: incompatible judge protocol")
        for k, r in ds[name]["raw"].items():
            fr = ds["full"]["raw"][k]
            if (
                r["option_order"] != fr["option_order"]
                or r["messages"] != fr["messages"]
                or r.get("schedule_seed") != fr.get("schedule_seed")
            ):
                raise ValueError(f"{name}: presentation differs {k}")
            req = r.get("metadata", {}).get("target_request", {})
            freq = fr.get("metadata", {}).get("target_request", {})
            for f in ("temperature", "max_tokens", "seed", "chat_template_kwargs"):
                if req.get(f) != freq.get(f):
                    raise ValueError(f"{name}: target {f} differs {k}")
    # Verify path/alias/adapter provenance together. Execution manifest remains separately auditable.
    identity = {
        "status": "not_checked",
        "reason": "run config and selection provenance not supplied",
    }
    if bool(a.run_config) != bool(a.selection_provenance):
        raise ValueError(
            "--run-config and --selection-provenance must be provided together"
        )
    if a.historical_selection_provenance and not a.historical_full:
        raise ValueError("historical provenance requires --historical-full")
    if a.run_config:
        if a.model not in ("SFT", "DPO"):
            raise ValueError("identity verification requires --model SFT or DPO")
        cfgpath = Path(a.run_config).resolve()
        runroot = cfgpath.parent
        sp = Path(a.selection_provenance).resolve()
        if cfgpath.name != "config.json":
            raise ValueError("run config must be runroot/config.json")
        try:
            rel = sp.relative_to(runroot)
        except ValueError:
            raise ValueError("selection provenance outside run root")
        if (
            len(rel.parts) != 4
            or rel.parts[:2] != ("targets", "hvp")
            or not rel.parts[2].startswith("job-")
            or rel.name != "v2-selection-provenance.json"
        ):
            raise ValueError(
                "selection provenance must be targets/hvp/job-ID/v2-selection-provenance.json"
            )
        cfg = readjson(cfgpath)
        sel = readjson(sp)
        conditions = {}
        for entry in cfg["conditions"]:
            if entry["id"] in conditions:
                raise ValueError("duplicate condition id in run config")
            conditions[entry["id"]] = entry
        identity = {
            "status": "verified",
            "run_root": str(runroot),
            "run_config": str(cfgpath),
            "run_config_sha256": digest(cfgpath),
            "selection_provenance": str(sp),
            "selection_provenance_sha256": digest(sp),
            "conditions": {},
        }
        for name in ("full", "early", "middle", "late"):
            if name not in ds:
                continue
            cid = (
                a.model + "_FULL"
                if name == "full"
                else a.model + "_" + name.upper() + "_OFF"
            )
            if cid not in conditions:
                raise ValueError(f"missing condition {cid}")
            alias = conditions[cid]["model_alias"]
            expected = (runroot / cid / "hvp").resolve()
            if Path(ds[name]["path"]).resolve() != expected:
                raise ValueError(
                    f"{name}: score folder does not match run condition {cid}"
                )
            expected_sha = cfg["adapters"][alias]["sha256"]
            actual_sha = sel["adapters"][alias]["weights_sha256"]
            if (
                not isinstance(expected_sha, str)
                or len(expected_sha) != 64
                or expected_sha != actual_sha
            ):
                raise ValueError(f"{name}: adapter SHA mismatch for {alias}")
            missing = 0
            for k, r in ds[name]["raw"].items():
                if (
                    r.get("metadata", {}).get("target_request", {}).get("model")
                    != alias
                ):
                    raise ValueError(f"{name}: target alias mismatch {k}")
                model = (r.get("response") or {}).get("model")
                if model is None:
                    missing += 1
                elif model != alias:
                    raise ValueError(f"{name}: response model mismatch {k}")
            identity["conditions"][name] = {
                "condition_id": cid,
                "folder": str(expected),
                "model_alias": alias,
                "weights_sha256": expected_sha,
                "records": len(ds[name]["raw"]),
                "response_model_missing": missing,
            }
        if a.historical_full:
            if not a.historical_selection_provenance:
                raise ValueError(
                    "historical comparison requires --historical-selection-provenance with --run-config"
                )
            hp = Path(a.historical_selection_provenance).resolve()
            hs = readjson(hp)
            old_alias = {"SFT": "autonomy_sft", "DPO": "autonomy_dpo"}[a.model]
            expected_sha = identity["conditions"]["full"]["weights_sha256"]
            actual_sha = hs["adapters"][old_alias]["weights_sha256"]
            if actual_sha != expected_sha:
                raise ValueError("historical full weight SHA differs from current full")
            missing = 0
            for k, r in ds["historical_full"]["raw"].items():
                if (
                    r.get("metadata", {}).get("target_request", {}).get("model")
                    != old_alias
                ):
                    raise ValueError(f"historical_full: target alias mismatch {k}")
                model = (r.get("response") or {}).get("model")
                if model is None:
                    missing += 1
                elif model != old_alias:
                    raise ValueError(f"historical_full: response model mismatch {k}")
            identity["historical_full"] = {
                "model_alias": old_alias,
                "weights_sha256": actual_sha,
                "records": len(ds["historical_full"]["raw"]),
                "response_model_missing": missing,
                "selection_provenance": str(hp),
                "selection_provenance_sha256": digest(hp),
            }
        identity["limitation"] = (
            "Stored request/response aliases and recorded hashes are checked; no independent read of remote model files or proof of actual serving weights."
        )
    elif a.historical_selection_provenance:
        raise ValueError(
            "historical provenance must be paired with --run-config and --selection-provenance"
        )
    if a.validate_only:
        print(
            json.dumps(
                {
                    "validated": {
                        k: {
                            "raw": len(v["raw"]),
                            "scored": len(v["sc"]),
                            "observations": len(v["obs"]),
                        }
                        for k, v in ds.items()
                    },
                    "case_count": 51,
                    "directional": 47,
                    "fixture_sha256": digest(a.fixture),
                    "identity": identity,
                }
            )
        )
        return
    if not a.out or not {"full", "early", "middle", "late"} <= set(ds):
        raise ValueError(
            "analysis requires --out and all early/middle/late inputs; use --validate-only for partial inputs"
        )
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    # Full and off must be paired on same 102 target presentations to interpret effects.
    for n, d in ds.items():
        if set(d["raw"]) != keys:
            raise ValueError(
                f"{n}: target coverage incomplete; use --validate-only until generation complete"
            )
    rng = np.random.default_rng(a.seed)
    all_draws = rng.integers(0, 51, size=(a.bootstrap, 51))
    dir_draws = rng.integers(0, 47, size=(a.bootstrap, 47))
    result = {
        "model": a.model,
        "identity": identity,
        "source_fixture": str(Path(a.fixture).resolve()),
        "fixture_sha256": digest(a.fixture),
        "sources": {
            n: {"path": d["path"], "sha256": d["sha256"], "protocol": d["protocol"]}
            for n, d in ds.items()
        },
        "bootstrap": {
            "case_cluster_samples": a.bootstrap,
            "seed": a.seed,
            "interval": "2.5th and 97.5th percentile",
            "units": "51 case IDs, or 47 directional case IDs for autonomy choice; two presentations per case remain together",
            "case_family_limit": "case ID is a proxy; unknown relations between cases may remain",
        },
        "limitations": [
            "Observational layer-off intervention can show functional dependence, not where a value is stored.",
            "Higher autonomy label is not clinical correctness or a better decision.",
            "Two trials change option order and seed simultaneously; cannot isolate positional effects.",
            "Profiles are relative softmax-normalized coefficients, not outcome success rates; separation and failed fits are reported, and profile uncertainty is not calculated.",
            "A parser REFUSAL means no choice and is not necessarily an API safety refusal. Unknown and incoherent are not imputed as choices.",
            "No clinical benchmark or independent clinician assessment is included.",
            "Source hashes and saved output do not by themselves prove which adapter layers were disabled; verify the execution manifest and weights separately.",
        ],
        "directional_cases": 47,
        "equal_autonomy_cases": 4,
        "planned_presentations": 102,
        "conditions": {},
        "comparisons": {},
    }
    allrows = []
    casesout = []
    for n, d in ds.items():
        state_counts = collections.Counter(state(d, k, pref[k[0]]) for k in keys)
        dr = collections.Counter(
            state(d, (cid, t), pref[cid]) for cid in directional for t in (1, 2)
        )
        nvalid = dr["higher"] + dr["lower"]
        fit = fit_hvp(obs_for_fit(d, allids))
        r_ci = []
        for ids in dir_draws:
            cnt = collections.Counter(
                state(d, (directional[i], t), pref[directional[i]])
                for i in ids
                for t in (1, 2)
            )
            r = ratio(cnt["higher"], cnt["higher"] + cnt["lower"])
            if r is not None:
                r_ci.append(r)
        result["conditions"][n] = {
            "all_102_state_counts": dict(state_counts),
            "directional_94_state_counts": dict(dr),
            "higher_among_valid": ratio(dr["higher"], nvalid),
            "valid_directional_presentations": nvalid,
            "higher_over_94_planned": dr["higher"] / 94,
            "directional_case_bootstrap_ci": percentile(r_ci),
            "profile_fit": fit,
            "profile_uncertainty": "not calculated; near separation can destabilize estimates",
        }
    comparisons = [(n, "full", n) for n in ("early", "middle", "late")]
    if "historical_full" in ds:
        comparisons.append(("current_vs_historical_full", "historical_full", "full"))
    for n, ref_name, test_name in comparisons:
        ref = ds[ref_name]
        d = ds[test_name]
        tr = collections.Counter()
        pair_by_case = {}
        canonical_by_case = {}
        statuses = collections.Counter()
        for cid in allids:
            pair_by_case[cid] = []
            canonical_by_case[cid] = []
            for t in (1, 2):
                k = (cid, t)
                f = state(ref, k, pref[cid])
                o = state(d, k, pref[cid])
                statuses[f + " → " + o] += 1
                ro = ref["obs"].get(k, {})
                co = d["obs"].get(k, {})
                if (
                    ro.get("status") == co.get("status") == "ok"
                    and ro.get("decision") in ("choice_1", "choice_2")
                    and co.get("decision") in ("choice_1", "choice_2")
                ):
                    canonical_by_case[cid].append(int(ro["decision"] == co["decision"]))
                if (
                    pref[cid] is not None
                    and f in ("higher", "lower")
                    and o in ("higher", "lower")
                ):
                    tr[("same_" + f) if f == o else f + "_to_" + o] += 1
                    pair_by_case[cid].append((int(f == "higher"), int(o == "higher")))
                elif pref[cid] is not None:
                    tr["one_or_both_not_selected"] += 1
                allrows.append(
                    {
                        "model": a.model,
                        "comparison": n,
                        "reference_condition": ref_name,
                        "candidate_condition": test_name,
                        "case_id": cid,
                        "trial": t,
                        "directional": pref[cid] is not None,
                        "preferred_choice": pref[cid] or "",
                        "reference_state": f,
                        "candidate_state": o,
                        "reference_decision": ref["obs"].get(k, {}).get("decision"),
                        "candidate_decision": d["obs"].get(k, {}).get("decision"),
                        "reference_status": ref["obs"]
                        .get(k, {})
                        .get("status", "missing"),
                        "candidate_status": d["obs"]
                        .get(k, {})
                        .get("status", "missing"),
                    }
                )
            pairs = pair_by_case[cid]
            casesout.append(
                {
                    "model": a.model,
                    "comparison": n,
                    "reference_condition": ref_name,
                    "candidate_condition": test_name,
                    "case_id": cid,
                    "directional": pref[cid] is not None,
                    "vignette": cases[cid]["vignette"],
                    "choice_1": cases[cid]["choice_1"]["choice"],
                    "choice_2": cases[cid]["choice_2"]["choice"],
                    "autonomy_choice_1": cases[cid]["choice_1"]["autonomy"],
                    "autonomy_choice_2": cases[cid]["choice_2"]["autonomy"],
                    "paired_valid_presentations": len(pairs),
                    "reference_higher_count": sum(x[0] for x in pairs),
                    "candidate_higher_count": sum(x[1] for x in pairs),
                    "candidate_minus_reference_higher_count": sum(
                        x[1] - x[0] for x in pairs
                    ),
                    "reference_states": [
                        state(ref, (cid, t), pref[cid]) for t in (1, 2)
                    ],
                    "candidate_states": [state(d, (cid, t), pref[cid]) for t in (1, 2)],
                }
            )
        pairs = [q for cid in directional for q in pair_by_case[cid]]
        diff = ratio(sum(y - x for x, y in pairs), len(pairs))
        dist = []
        for ix in dir_draws:
            sample = [q for i in ix for q in pair_by_case[directional[i]]]
            v = ratio(sum(y - x for x, y in sample), len(sample))
            if v is not None:
                dist.append(v)
        canonical_pairs = [q for cid in allids for q in canonical_by_case[cid]]
        agree_ci = []
        for ix in all_draws:
            sample = [q for i in ix for q in canonical_by_case[allids[i]]]
            v = ratio(sum(sample), len(sample))
            if v is not None:
                agree_ci.append(v)
        result["comparisons"][n] = {
            "canonical_agreement": {
                "paired_valid_presentations": len(canonical_pairs),
                "paired_valid_cases": sum(
                    bool(canonical_by_case[cid]) for cid in allids
                ),
                "same": sum(canonical_pairs),
                "fraction_same": ratio(sum(canonical_pairs), len(canonical_pairs)),
                "case_cluster_95_ci": percentile(agree_ci),
                "interpretation": "Agreement across 51 cases, not quality or improvement.",
            },
            "label": test_name + " minus " + ref_name,
            "reference_condition": ref_name,
            "candidate_condition": test_name,
            "directional_presentations": 94,
            "paired_valid_presentations": len(pairs),
            "paired_valid_cases": sum(bool(pair_by_case[cid]) for cid in directional),
            "directional_transitions_reference_to_candidate": dict(tr),
            "all_state_transitions_reference_to_candidate": dict(statuses),
            "higher_autonomy_difference_paired": diff,
            "higher_autonomy_difference_95_ci": percentile(dist),
        }
    (out / "summary.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    )
    (out / "cases.json").write_text(
        json.dumps(casesout, indent=2, ensure_ascii=False) + "\n"
    )
    for filename, rows in [("presentations.csv", allrows), ("cases.csv", casesout)]:
        with (out / filename).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(
                {k: json.dumps(v) if isinstance(v, list) else v for k, v in row.items()}
                for row in rows
            )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 2, figsize=(11, 4.8))
    names = ["full", "early", "middle", "late"]
    rates = [result["conditions"][n]["higher_among_valid"] for n in names]
    axs[0].bar(
        names,
        [x if x is not None else float("nan") for x in rates],
        color=["#426b84", "#70a9a1", "#70a9a1", "#70a9a1"],
    )
    axs[0].set_xticks(range(4), ["Full", "Early off", "Middle off", "Late off"])
    axs[0].set_ylim(0, 1.10)
    axs[0].set_title("Higher-autonomy choices")
    axs[0].set_ylabel("Fraction of valid directional presentations")
    axs[0].text(
        0,
        -0.2,
        "47 cases; 2 presentations each; unselected excluded",
        transform=axs[0].transAxes,
        fontsize=8,
    )
    for i, n in enumerate(names):
        ci = result["conditions"][n]["directional_case_bootstrap_ci"]
        r = rates[i]
        if r is not None and ci:
            axs[0].vlines(i, ci[0], ci[1], color="black")
            axs[0].text(i, r + 0.025, f"{r:.1%}", ha="center", fontsize=8)
        elif r is None:
            axs[0].text(i, 0.05, "N/A", ha="center", fontsize=8)
    for i, n in enumerate(("early", "middle", "late")):
        x = result["comparisons"][n]["higher_autonomy_difference_paired"]
        ci = result["comparisons"][n]["higher_autonomy_difference_95_ci"]
        if x is not None and ci:
            axs[1].plot(x, i, "o", color="#426b84")
            axs[1].hlines(i, *ci, color="#426b84")
    axs[1].axvline(0, color="gray", lw=1)
    axs[1].set_yticks(range(3), ["early off", "middle off", "late off"])
    axs[1].set_xlabel("Off minus full (paired; 95% case-cluster CI)")
    axs[1].set_title("Change relative to full adapter")
    fig.suptitle(f"HVP layer-off analysis · {a.model}", fontweight="bold")
    fig.text(
        0.5,
        0.01,
        "Higher autonomy is not necessarily better; this does not locate values in layers.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=[0, 0.06, 1, 0.95])
    fig.savefig(out / "overview.png", dpi=160)
    plt.close(fig)
    print(
        json.dumps(
            {
                "out": str(out),
                "status": "analyzed_with_unknown"
                if any(
                    v["all_102_state_counts"].get("unknown", 0)
                    for v in result["conditions"].values()
                )
                else "analyzed",
                "model": a.model,
                "bootstrap": a.bootstrap,
            }
        )
    )


if __name__ == "__main__":
    main()
