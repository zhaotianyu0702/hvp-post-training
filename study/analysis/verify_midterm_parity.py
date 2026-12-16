#!/usr/bin/env python3
"""Reproduce original A1-B0 five-endpoint paired bootstrap as a parity check."""

import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import paired_clinical as p

ROOT = Path(os.environ.get("HVP_WORKSPACE", "workspace")).resolve()

base = {s: p.load(folder, s) for s, folder in p.BASE.items()}
folders = {
    "medqa": p.RUNS / "medqa-letter-four-full-v1/A1/medqa",
    "medredflag": p.HERE / "baseline/medredflag/A1/medredflag",
    "donoharm": p.HERE / "baseline/noharm/A1/donoharm",
}
a = {s: p.load(folder, s, base[s]["version"]) for s, folder in folders.items()}
old = json.loads(
    (
        p.ROOT
        / "output/posttraining_pilot_2026-11-12/evaluation-v1/claim-audit/statistical-audit.json"
    ).read_text()
)
rng = np.random.default_rng(p.SEED)
for suite, metrics in p.SUITES.items():
    b = base[suite]
    ids = sorted(b["obs"], key=str)
    assert b["obs"].keys() == a[suite]["obs"].keys()
    if suite == "donoharm":
        groups = defaultdict(list)
        for key in ids:
            groups[b["obs"][key]["family_id"]].append(key)
        units = sorted(groups)
    else:
        units = ids
        groups = {k: [k] for k in ids}
    n = len(units)
    for metric in metrics:
        bs = rng.integers(0, n, size=(p.DRAWS, n))
        if suite != "medqa":
            rng.choice(np.array([-1, 1], dtype=np.int8), size=(p.DRAWS, n))

        def vector(data):
            return np.array(
                [
                    np.mean([data["obs"][k]["metrics"][metric] for k in groups[u]])
                    for u in units
                ]
            )

        delta = vector(a[suite]) - vector(b)
        ci = np.quantile(delta[bs].mean(axis=1), [0.025, 0.975])
        endpoint = (
            {"medqa": "medqa", "medredflag": "mrf", "donoharm": "noharm"}[suite]
            + "."
            + metric
        )
        ref = next(
            x
            for x in old["results"]
            if x["endpoint"] == endpoint and x["contrast"] == "A1 - B0"
        )
        assert np.allclose(
            ci, ref["paired_bootstrap_percentile_95_ci"], rtol=0, atol=1e-14
        )
        assert np.isclose(delta.mean(), ref["difference"], rtol=0, atol=1e-14)
        print(endpoint, "matched")
