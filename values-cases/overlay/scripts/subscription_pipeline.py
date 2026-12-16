#!/usr/bin/env python3
"""Run native PubMed extraction and case generation using ChatGPT subscription auth.

Inputs are complete, locally downloaded article Markdown files. Outputs are kept
under a new isolated run directory; this command never writes to ValueBench.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import shutil
from pathlib import Path

from scripts import local_pubmed_batch as batch

MODEL = "codex/gpt-6-luna"


def recover_failed(run_dir: Path, summary: dict, workers: int = 8) -> dict | None:
    """Retry only failed one-case shards; preserve the original concurrency result."""
    if any(item["attempts"] != 1 for item in summary["shard_results"]):
        raise batch.BatchError("Recovery requires one seed per original shard.")
    original_stage = run_dir / "benchmarks" / summary["label"]
    failed = [item for item in summary["shard_results"] if item["valid_cases"] == 0]
    if not failed:
        return None
    work = run_dir / "recovery-work"
    if work.exists():
        raise batch.BatchError("A recovery workspace already exists; inspect it before another retry.")
    (work / "seeds").mkdir(parents=True)
    for item in failed:
        seed_file = original_stage / f"shard-{item['shard']:03d}" / "seeds" / "seed-00000.json"
        shutil.copyfile(seed_file, work / "seeds" / f"seed-{item['shard']:03d}.json")
    active = min(workers, len(failed))
    label = f"workers-{active}-recovery"
    recovery = batch.benchmark(run_dir=work, workers=active, count=len(failed), label=label, model=MODEL)
    source = work / "benchmarks" / label
    destination = run_dir / "benchmarks" / label
    shutil.move(str(source), destination)
    # All case paths in the summary are stage-relative. Record the origin of
    # this additional workload without rewriting the first test's statistics.
    recovery["recovery_of"] = summary["label"]
    recovery["failed_original_shards"] = [item["shard"] for item in failed]
    batch._atomic_json(destination / "summary.json", recovery)
    return recovery


def resume_prepare(run_dir: Path, articles_dir: Path, workers: int, env: dict,
                   model: str = MODEL) -> dict:
    """Retry incomplete articles with the same native extractor, preserving attempt logs."""
    manifest_path = run_dir / "prepare-manifest.json"
    original = json.loads(manifest_path.read_text(encoding="utf-8"))
    if original.get("model") != model:
        raise batch.BatchError("Refusing to resume a run created with another model.")
    if original.get("status") == "complete":
        return original
    manifests = {}
    for path in (run_dir / "extracted-seeds").rglob("_manifests/*.json"):
        manifests[path.stem] = json.loads(path.read_text(encoding="utf-8"))
    pending = []
    for path in sorted(articles_dir.rglob("*.md")):
        record = manifests.get(path.stem, {})
        if (not record or record.get("errors") or not record.get("chunks_planned")
                or record.get("chunks_processed", 0) < record.get("chunks_planned", 0)):
            pending.append(path)
    attempt = len(list(run_dir.glob("prepare-retry-*.log"))) + 1
    batch._atomic_json(run_dir / f"prepare-before-retry-{attempt:02d}.json", original)
    child = batch._child_env(env, run_dir, usage_path=run_dir / "prepare-api-usage.jsonl", model=model)
    command = [batch.sys.executable, "-m", "src.cli.__main__", "--config", str(run_dir / "config.yaml"),
               "ingest", "run", *(str(path) for path in pending), "--out", str(run_dir / "extracted-seeds"),
               "--force", "--no-grade", "--workers", str(workers), "--model", model]
    code, _, elapsed = batch._run_command(command, cwd=batch.REPO_ROOT, env=child,
        log_path=run_dir / f"prepare-retry-{attempt:02d}.log", secrets=batch._secret_values(env))
    for old_selected in (run_dir / "seeds").rglob("*.json"):
        old_selected.unlink()
    selected, raw_count = batch._prepare_seeds(run_dir / "extracted-seeds", run_dir / "seeds")
    # Old errors remain in their attempt logs. Reconcile current completeness from
    # the newly written native manifests, not an earlier attempt's error count.
    metrics = batch._prepare_accounting(run_dir, original["article_files"], "")
    updated = {**original, **metrics, "ended_at_utc": batch._utc(),
               "duration_seconds": original["duration_seconds"] + elapsed,
               "seeds": selected, "selected_seed_records": len(selected),
               "extracted_seed_records": raw_count, "exit_code": code,
               "completed_with_errors": metrics["status"] != "complete"}
    updated.setdefault("recovery_attempts", []).append({"attempt": attempt,
        "articles": len(pending), "duration_seconds": elapsed, "exit_code": code,
        "initial_failed_chunks": original.get("failed_chunks", 0)})
    batch._atomic_json(manifest_path, updated)
    return updated


def run(*, run_dir: Path, articles_dir: Path, workers: int = 64,
        count: int = 64, extract_workers: int = 16, resume: bool = False) -> dict:
    if workers < 1 or count < workers:
        raise batch.BatchError("Require count >= workers >= 1.")
    env = batch._load_env(batch.REPO_ROOT, model=MODEL)
    login = subprocess.run(["codex", "login", "status"], env=env,
                           capture_output=True, text=True, timeout=15)
    if login.returncode or "Logged in using ChatGPT" not in login.stdout + login.stderr:
        raise batch.BatchError("Sign in using `codex login` with your ChatGPT subscription first.")
    if resume:
        prepared = resume_prepare(run_dir, articles_dir, extract_workers, env)
    else:
        prepared = batch.prepare(run_dir=run_dir, articles_dir=articles_dir,
                                 workers=extract_workers, model=MODEL, environ=env)
    if prepared["status"] != "complete":
        raise batch.BatchError("Extraction is partial; inspect prepare-manifest.json before generation.")
    unique_seeds = {
        " ".join(str(item["seed"].get("case", "")).casefold().split())
        for item in prepared["seeds"]
    }
    if len(unique_seeds) < count:
        raise batch.BatchError(f"Only {len(unique_seeds)} unique autonomy seeds; need {count}. No seed wrap allowed.")
    # Deduplicate across overlapping article chunks before selecting the workload.
    seen = set()
    for path in sorted((run_dir / "seeds").rglob("*.json")):
        rows = json.loads(path.read_text(encoding="utf-8"))
        kept = []
        for seed in rows:
            fingerprint = " ".join(str(seed.get("case", "")).casefold().split())
            if fingerprint not in seen:
                kept.append(seed)
                seen.add(fingerprint)
        path.write_text(json.dumps(kept, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    generated = batch.benchmark(run_dir=run_dir, workers=workers, count=count,
                                label=f"workers-{workers}-subscription", model=MODEL, environ=env)
    result = {
        "model": MODEL, "billing_mode": "subscription_shared_quota",
        "openrouter_calls": 0, "api_usd_cost": None,
        "fully_extracted_articles": prepared["fully_processed_articles"],
        "extracted_seed_records": prepared["extracted_seed_records"],
        "unique_autonomy_seeds": len(unique_seeds),
        "extraction_seconds": prepared["duration_seconds"],
        "generation": generated,
        "total_stage_seconds": prepared["duration_seconds"] + generated["elapsed_seconds_wall"],
    }
    batch._atomic_json(run_dir / "subscription-summary.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--articles-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--extract-workers", type=int, default=16)
    parser.add_argument("--resume", action="store_true", help="Retry incomplete articles and then generate; never overwrite a generation stage.")
    args = parser.parse_args()
    try:
        result = run(run_dir=args.run_dir.resolve(), articles_dir=args.articles_dir.resolve(),
                     workers=args.workers, count=args.count, extract_workers=args.extract_workers,
                     resume=args.resume)
    except (batch.BatchError, OSError, subprocess.TimeoutExpired) as exc:
        print(str(exc))
        return 1
    print(json.dumps({key: result[key] for key in (
        "model", "fully_extracted_articles", "unique_autonomy_seeds", "total_stage_seconds")}, indent=2))
    print(json.dumps({key: result["generation"][key] for key in (
        "attempts", "valid_cases", "cases_per_minute", "status")}, indent=2))
    return 0 if result["generation"]["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
