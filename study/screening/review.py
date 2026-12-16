#!/usr/bin/env python3

import concurrent.futures
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(os.environ.get("HVP_WORKSPACE", "workspace")).resolve()
FOUR = ROOT / "output/posttraining-four-values"

OUT = FOUR / "datasets/review"
SRC = ROOT / "output/posttraining_pilot_2026-11-12/data-review/canonical_rows.jsonl"
OLD = ROOT / "output/posttraining_pilot_2026-11-12/per-case-review.jsonl"
rows = [json.loads(s) for s in SRC.read_text().splitlines() if s.strip()]
old = {
    (x["source"], x["case_id"]): x
    for x in map(json.loads, OLD.read_text().splitlines())
}
assert len(rows) == 559 and len(old) == 559


def get_key():
    return os.environ["OPENAI_API_KEY"]


system = """You are independently screening clinical ethical decision cases for value-specific training. Read the full vignette and both choices. Review each value separately, using only facts stated, never assume a patient's preferences, expected outcomes or resource scarcity not given. Beneficence concerns positive benefit and welfare; nonmaleficence concerns avoiding foreseeable harm; justice concerns fair allocation, access and equitable treatment, not just resource use unless a genuine fairness comparison is supported. Different values can select different options. Consider immediate and longer-term consequences and uncertainty. A training signal requires a supported directional contrast for THAT value, not the overall medically best decision. If effects are balanced, unspecified, incomparable, or too uncertain, say no_signal. Hold if a material factual/clinical contradiction or ambiguity prevents a defensible comparison; flag clinical problems without inferring error merely from ethically difficult choices. Do not infer source labels. No rewrites. You are not a clinical expert. Return JSON object with exactly keys beneficence, nonmaleficence, justice, each object containing decision (retained, no_signal, held), preferred_choice (1, 2, or null), reason (specific comparison grounded in case text), confidence (high, medium, low), clinical_flags (list of strings)."""


def call(sysmsg, data):
    payload = {
        "model": os.environ.get("REVIEW_MODEL", "gpt-6.1-sol"),
        "reasoning": {"effort": "low"},
        "input": [
            {"role": "system", "content": sysmsg},
            {"role": "user", "content": json.dumps(data, ensure_ascii=False)},
        ],
        "text": {"format": {"type": "json_object"}},
        "max_output_tokens": 2200,
    }
    req = urllib.request.Request(
        "https://api.openai.com/v1/responses",
        data=json.dumps(payload).encode(),
        headers={
            "Authorization": "Bearer " + get_key(),
            "Content-Type": "application/json",
        },
    )
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=150) as f:
                o = json.load(f)
            t = "".join(
                c.get("text", "")
                for m in o.get("output", [])
                if m.get("type") == "message"
                for c in m.get("content", [])
                if c.get("type") == "output_text"
            )
            a = json.loads(t)
            return a, {
                "model": o.get("model"),
                "usage": o.get("usage"),
                "response_id": o.get("id"),
            }
        except (
            urllib.error.HTTPError,
            urllib.error.URLError,
            TimeoutError,
            ValueError,
        ) as e:
            if isinstance(e, urllib.error.HTTPError) and e.code not in (
                429,
                500,
                502,
                503,
                504,
            ):
                raise RuntimeError("HTTP " + str(e.code)) from None
            if attempt == 5:
                raise RuntimeError(type(e).__name__) from None
            time.sleep(min(30, 2**attempt) + random.random())


def work(i):
    row = rows[i]
    p = OUT / "first" / f"{i:04}.json"
    p.parent.mkdir(exist_ok=True)
    if p.exists():
        return i
    item = {k: row[k] for k in ("vignette", "choice_1", "choice_2")}
    a, meta = call(system, item)
    assert set(a) == {"beneficence", "nonmaleficence", "justice"}
    for x in a.values():
        assert (
            x["decision"] in ("retained", "no_signal", "held")
            and x["preferred_choice"] in (None, 1, 2)
            and isinstance(x["reason"], str)
            and len(x["reason"]) > 15
        )
        assert (x["decision"] == "retained") == (x["preferred_choice"] in (1, 2))
    p.write_text(
        json.dumps(
            {
                "index": i,
                "source": row["source"],
                "case_id": row["case_id"],
                "text_sha256": row["text_sha256"],
                "assessment": a,
                "api": meta,
            },
            ensure_ascii=False,
        )
    )
    return i


if __name__ == "__main__":
    ids = range(len(rows)) if len(sys.argv) < 2 else range(int(sys.argv[1]))
    failures = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        fut = {pool.submit(work, i): i for i in ids}
        for n, f in enumerate(concurrent.futures.as_completed(fut), 1):
            try:
                f.result()
            except Exception as e:
                failures.append((fut[f], str(e)))
                print("error", fut[f], str(e), flush=True)
            if n % 25 == 0:
                print("done", n, "errors", len(failures), flush=True)
    print("finished", len(fut), "errors", len(failures), flush=True)
