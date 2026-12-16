#!/usr/bin/env python3
"""Prepare PubMed seeds and run bounded, isolated generation benchmarks.

This orchestrator reuses the repository's ingest and generation CLI. It does
not download articles or upload cases; pass freshly fetched article Markdown to
``prepare``, then review ``benchmark`` output before exporting it to Sheets.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import signal
import statistics
import subprocess
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Sequence

import yaml
from dotenv import dotenv_values


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
MODEL = "openai/gpt-5.2"
TIMEOUT_SECONDS = 2400
_PROCESS_LOCK = __import__("threading").Lock()
_ACTIVE_PROCESSES: set[subprocess.Popen] = set()


class BatchError(RuntimeError):
    """An actionable local orchestration error with no secret-bearing details."""


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_name(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", value):
        raise BatchError("Label may contain only letters, numbers, dot, underscore, and hyphen.")
    return value


def _load_env(repo_root: Path, environ: Mapping[str, str] | None = None,
              model: str = MODEL) -> dict[str, str]:
    env = {k: str(v) for k, v in dotenv_values(repo_root / ".env").items() if v is not None}
    env.update(dict(os.environ if environ is None else environ))
    if model.startswith("openai-api/"):
        local = dotenv_values(repo_root / ".env.openai-api.local")
        # The process environment takes precedence; the local file is dedicated
        # to this mode and may contain only the explicitly selected API key.
        supplied = dict(os.environ if environ is None else environ)
        key = supplied.get("OPENAI_API_KEY") or local.get("OPENAI_API_KEY")
        for name in ("OPENROUTER_API_KEY", "CODEX_API_KEY", "OPENAI_BASE_URL"):
            env.pop(name, None)
        if not key or not str(key).strip():
            raise BatchError("Missing required configuration: OPENAI_API_KEY.")
        env["OPENAI_API_KEY"] = str(key).strip()
        return env
    if model.startswith("codex/"):
        for name in ("OPENROUTER_API_KEY", "OPENAI_API_KEY", "CODEX_API_KEY", "OPENAI_BASE_URL"):
            env.pop(name, None)
        return env
    missing = [name for name in ("OPENROUTER_API_KEY",) if not env.get(name, "").strip()]
    if missing:
        raise BatchError("Missing required configuration: " + ", ".join(missing) + ".")
    return env


def _secret_values(env: Mapping[str, str]) -> list[str]:
    vals = [v.strip() for k, v in env.items()
            if v and re.search(r"KEY|TOKEN|SECRET|PASSWORD", k, re.I) and v.strip()]
    return sorted(set(vals), key=len, reverse=True)


def _sanitize(text: str, secrets: Sequence[str]) -> str:
    for secret in secrets:
        text = text.replace(secret, "[REDACTED]")
    return re.sub(r"sk-[A-Za-z0-9_-]{8,}", "[REDACTED]", text)


def _terminate_process_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        # The worker thread owns communicate()/pipe reads. Reading those pipes
        # a second time during cancellation can deadlock the orchestrator.
        proc.wait(timeout=10)
    except Exception:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except Exception:
            pass


def _terminate_active_processes() -> None:
    with _PROCESS_LOCK:
        active = list(_ACTIVE_PROCESSES)
    for proc in active:
        _terminate_process_group(proc)


def _run_config(run_dir: Path, *, phase: str, model: str = MODEL) -> dict:
    data_dir = run_dir / "data"
    seeds_dir = run_dir / "seeds"
    cases_dir = run_dir / "cases"
    return {
        "logging": {
            "version": 1, "disable_existing_loggers": False,
            "formatters": {"plain": {"format": "%(levelname)s %(name)s: %(message)s"}},
            "handlers": {"console": {"class": "logging.StreamHandler", "level": "WARNING",
                                      "formatter": "plain", "stream": "ext://sys.stderr"}},
            "loggers": {}, "root": {"level": "WARNING", "handlers": ["console"]},
        },
        "paths": {
            "data_dir": str(data_dir), "cases_dir": str(cases_dir),
            "seed_dir": str(seeds_dir), "extracted_seed_dir": str(seeds_dir),
            "source_dir": str(run_dir / "articles"), "pubmed_dir": str(run_dir / "articles"),
            "pubmed_seed_dir": str(seeds_dir), "screen_dir": str(data_dir / "screen"),
            "embeddings_dir": str(data_dir / "embeddings"),
        },
        "generator": {
            "model_name": model, "refinement_iterations": 1, "seed_mode": "source",
            "source": {"seed_paths": [str(seeds_dir)], "scenario_types": ["within"]},
            "diversity_gate": {"enabled": False},
        },
        "ingest": {"model_name": model, "grading": {"enabled": False}},
        "pubmed": {"email": None, "api_key": None},
    }


def _write_config(directory: Path, *, phase: str, model: str = MODEL) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "config.yaml"
    path.write_text(yaml.safe_dump(_run_config(directory, phase=phase, model=model), sort_keys=False),
                    encoding="utf-8")
    return path


def _child_env(env: Mapping[str, str], run_dir: Path, *, usage_path: Path, model: str = MODEL) -> dict[str, str]:
    config = _run_config(run_dir, phase="run", model=model)
    pinned = {"paths", "generator", "ingest", "logging"}
    child = {k: v for k, v in env.items() if k.split("__", 1)[0].lower() not in pinned}
    for section in pinned:
        child[section] = json.dumps(config[section])
    child["VALUEBENCH_USAGE_LOG"] = str(usage_path)
    return child


def _run_command(command: Sequence[str], *, cwd: Path, env: Mapping[str, str],
                 log_path: Path, secrets: Sequence[str], timeout: int = TIMEOUT_SECONDS,
                 popen_factory=subprocess.Popen) -> tuple[int, str, float]:
    """Run in its own process group, saving redacted logs and enforcing a timeout."""
    started = time.perf_counter()
    try:
        proc = popen_factory(list(command), cwd=cwd, env=dict(env), text=True,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             start_new_session=True)
        with _PROCESS_LOCK:
            _ACTIVE_PROCESSES.add(proc)
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        _terminate_process_group(proc)
        log_path.write_text("Process timed out; output suppressed.\n", encoding="utf-8")
        raise BatchError(f"Pipeline timed out after {timeout} seconds; see {log_path}.") from None
    except KeyboardInterrupt:
        _terminate_process_group(proc)
        raise
    except Exception:
        log_path.write_text("Pipeline command could not start; details suppressed.\n", encoding="utf-8")
        raise BatchError(f"Pipeline command could not start; see {log_path}.") from None
    finally:
        if "proc" in locals():
            with _PROCESS_LOCK:
                _ACTIVE_PROCESSES.discard(proc)
    elapsed = time.perf_counter() - started
    output = _sanitize(f"STDOUT\n{stdout or ''}\nSTDERR\n{stderr or ''}", secrets)
    log_path.write_text(output, encoding="utf-8")
    return proc.returncode, output, elapsed


def _atomic_json(path: Path, value: object) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _provider_error_indicators(text: str) -> dict[str, int]:
    """Count provider failures using request-attempt log lines, not nested payload repeats."""
    attempts = [line for line in text.splitlines() if "API call failed on attempt" in line]
    if not attempts:
        attempts = text.splitlines()
    return {
        "http_402_indicators": sum(bool(re.search(r'"code"\s*:\s*402|\bHTTP\s*402\b', line)) for line in attempts),
        "http_429_indicators": sum(bool(re.search(r'"code"\s*:\s*429|\bHTTP\s*429\b', line)) for line in attempts),
        "in_flight_budget_exhausted_indicators": sum(
            "in_flight_budget_exhausted" in line for line in attempts),
    }


def _prepare_accounting(run_dir: Path, article_count: int, log_text: str) -> dict:
    manifests = []
    for path in sorted((run_dir / "extracted-seeds").rglob("_manifests/*.json")):
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(value, dict):
            manifests.append(value)
    match = re.search(r"^chunks\s*:\s*(\d+)", log_text, re.M)
    planned_chunks = int(match.group(1)) if match else sum(int(m.get("chunks_planned", 0)) for m in manifests)
    processed_chunks = sum(int(m.get("chunks_processed", 0)) for m in manifests)
    failed_chunks = sum(len(m.get("errors") or []) for m in manifests)
    fully_completed = sum(
        not m.get("errors") and int(m.get("chunks_processed", 0)) >= int(m.get("chunks_planned", 0))
        for m in manifests
    )
    partial_articles = sum(
        bool(m.get("errors")) or int(m.get("chunks_processed", 0)) < int(m.get("chunks_planned", 0))
        for m in manifests
    )
    written_match = re.search(r"^Wrote\s+(\d+) new seed case", log_text, re.M)
    error_match = re.search(r"^(\d+) chunk/file error", log_text, re.M)
    indicators = _provider_error_indicators(log_text)
    accounted_unprocessed = max(0, planned_chunks - processed_chunks - failed_chunks)
    unmanifested_articles = max(0, article_count - len(manifests))
    complete = (unmanifested_articles == 0 and partial_articles == 0 and failed_chunks == 0
                and processed_chunks >= planned_chunks)
    if complete:
        status = "complete"
    elif manifests:
        status = "partial"
    else:
        status = "failed"
    return {
        "status": status,
        "planned_articles": article_count,
        "manifested_articles": len(manifests),
        "fully_processed_articles": fully_completed,
        "partial_articles": partial_articles,
        "unprocessed_articles": unmanifested_articles,
        "planned_chunks": planned_chunks,
        "manifested_planned_chunks": sum(int(m.get("chunks_planned", 0)) for m in manifests),
        "processed_chunks": processed_chunks,
        "failed_chunks": max(failed_chunks, int(error_match.group(1)) if error_match else 0),
        "unprocessed_chunks": accounted_unprocessed,
        "seed_cases_written": int(written_match.group(1)) if written_match else sum(
            int(m.get("cases_written", 0)) for m in manifests),
        **indicators,
    }


def refresh_prepare_manifest(run_dir: Path) -> dict:
    """Reconcile an existing prepare manifest with CLI output and per-article manifests."""
    path = run_dir / "prepare-manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    log_text = (run_dir / "prepare.log").read_text(encoding="utf-8", errors="replace")
    metrics = _prepare_accounting(run_dir, int(manifest.get("article_files", 0)), log_text)
    manifest.update(metrics)
    manifest["completed_with_errors"] = metrics["status"] != "complete"
    _atomic_json(path, manifest)
    return manifest


def refresh_benchmark_summary(stage: Path) -> dict:
    """Reconcile existing shard summaries against logs, without running a model."""
    path = stage / "summary.json"
    summary = json.loads(path.read_text(encoding="utf-8"))
    totals = {"http_402_indicators": 0, "http_429_indicators": 0,
              "in_flight_budget_exhausted_indicators": 0}
    failed_shards = 0
    for result in summary.get("shard_results", []):
        log_path = stage / result.get("log", f"shard-{int(result.get('shard', 0)):03d}/generate.log")
        log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
        indicators = _provider_error_indicators(log_text)
        result.update(indicators)
        for key in totals:
            totals[key] += indicators[key]
        if (result.get("exit_code") not in (0, None) or indicators["http_402_indicators"]
                or indicators["http_429_indicators"]
                or indicators["in_flight_budget_exhausted_indicators"]):
            failed_shards += 1
            if result.get("error") is None:
                result["error"] = ("provider_http_402" if indicators["http_402_indicators"] else
                                    "provider_http_429" if indicators["http_429_indicators"] else
                                    "provider_in_flight_budget_exhausted")
    summary.update({**totals,
                    "failed_shards": failed_shards,
                    "status": "partial" if summary.get("valid_cases", 0) < summary.get("requested_count", 0)
                    or failed_shards else "complete"})
    _atomic_json(path, summary)
    return summary


def _prepare_seeds(seed_dir: Path, output_dir: Path) -> tuple[list[dict], int]:
    """Filter valid within seeds involving Autonomy, retaining raw fields/provenance."""
    output_dir.mkdir(parents=True, exist_ok=True)
    selected: list[dict] = []
    source_count = 0
    for path in sorted(seed_dir.rglob("*.json")):
        if path.name.startswith("_") or any(part.startswith("_") for part in path.relative_to(seed_dir).parts):
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, list):
            continue
        source_count += len(data)
        keep = [item for item in data if isinstance(item, dict)
                and item.get("scenario_type", "within") == "within"
                and "Autonomy" in (item.get("value_1"), item.get("value_2"))]
        if keep:
            rel = path.relative_to(seed_dir)
            target = output_dir / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(keep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            selected.extend({"source_file": rel.as_posix(), "seed": item} for item in keep)
    return selected, source_count


def prepare(*, run_dir: Path, articles_dir: Path, workers: int = 8,
            model: str = MODEL,
            repo_root: Path = REPO_ROOT, environ: Mapping[str, str] | None = None,
            popen_factory=subprocess.Popen) -> dict:
    if workers < 1:
        raise BatchError("workers must be at least 1.")
    if not articles_dir.is_dir() or not list(articles_dir.rglob("*.md")):
        raise BatchError("articles-dir must contain freshly fetched .md article files.")
    if run_dir.exists() and any(run_dir.iterdir()):
        raise BatchError(f"Run directory must be empty: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    start = _utc()
    (run_dir / "articles").symlink_to(articles_dir.resolve(), target_is_directory=True)
    extracted = run_dir / "extracted-seeds"
    selected_dir = run_dir / "seeds"
    (run_dir / "cases").mkdir()
    config_path = _write_config(run_dir, phase="prepare", model=model)
    env = _load_env(repo_root, environ, model=model)
    secrets = _secret_values(env)
    child = _child_env(env, run_dir, usage_path=run_dir / "prepare-api-usage.jsonl", model=model)
    command = [sys.executable, "-m", "src.cli.__main__", "--config", str(config_path),
               "ingest", "run", str(articles_dir.resolve()), "--out", str(extracted),
               "--no-grade", "--workers", str(workers), "--model", model]
    code, output, elapsed = _run_command(command, cwd=repo_root, env=child,
                                         log_path=run_dir / "prepare.log", secrets=secrets,
                                         popen_factory=popen_factory)
    selected, extracted_count = _prepare_seeds(extracted, selected_dir)
    manifest = {
        "stage": "prepare", "started_at_utc": start, "ended_at_utc": _utc(),
        "duration_seconds": elapsed, "model": model, "workers": workers,
        "article_files": len(list(articles_dir.rglob("*.md"))),
        "command": command, "exit_code": code, "extracted_seed_records": extracted_count,
        "selected_seed_records": len(selected), "seed_filter": "within with Autonomy in value_1/value_2",
        "seeds": selected,
        "pipeline": {"chunk_grading": False, "limit_chunks": None,
                     "generation_refinement_iterations": 1, "diversity_gate": False},
    }
    manifest.update(_prepare_accounting(
        run_dir, manifest["article_files"],
        (run_dir / "prepare.log").read_text(encoding="utf-8", errors="replace"),
    ))
    manifest["completed_with_errors"] = manifest["status"] != "complete"
    _atomic_json(run_dir / "prepare-manifest.json", manifest)
    if code:
        raise BatchError(f"Ingest failed (exit {code}); see {run_dir / 'prepare.log'}.")
    if not selected:
        raise BatchError("No extracted Autonomy within seeds; see prepare-manifest.json and prepare.log.")
    return manifest


def _balanced_seed_order(seeds: list[dict]) -> list[dict]:
    """Interleave source articles so a short benchmark samples the corpus broadly."""
    groups: dict[str, list[dict]] = {}
    for seed in seeds:
        groups.setdefault(str(seed.get("source_file", "")), []).append(seed)
    return [groups[key][i] for i in range(max(map(len, groups.values()), default=0))
            for key in groups if i < len(groups[key])]


def _fully_extracted_seed_files(run_dir: Path) -> set[str]:
    """Map successful per-article extraction manifests back to seed JSON paths."""
    extracted = run_dir / "extracted-seeds"
    complete = set()
    for path in extracted.rglob("_manifests/*.json"):
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        planned = int(manifest.get("chunks_planned", 0))
        processed = int(manifest.get("chunks_processed", 0))
        if manifest.get("errors") or processed < planned:
            continue
        seed_path = path.parent.parent / f"{path.stem}.json"
        if seed_path.is_file():
            complete.add(seed_path.relative_to(extracted).as_posix())
    return complete


def _partition_seeds(seeds: list[dict], count: int, workers: int,
                     seed_offset: int = 0) -> list[list[dict]]:
    if not seeds:
        raise BatchError("No prepared seeds found; run prepare first.")
    if count < 1 or workers < 1:
        raise BatchError("count and workers must be at least 1.")
    if workers > count:
        raise BatchError("workers cannot exceed count.")
    if seed_offset < 0:
        raise BatchError("seed_offset must be nonnegative.")
    ordered = _balanced_seed_order(seeds)
    return [[ordered[(seed_offset + i) % len(ordered)] for i in range(shard, count, workers)]
            for shard in range(workers)]


def _case_files(directory: Path) -> list[Path]:
    return sorted(directory.glob("case_*.json")) if directory.is_dir() else []


def benchmark(*, run_dir: Path, workers: int, count: int, label: str,
              seed_offset: int = 0,
              model: str = MODEL,
              repo_root: Path = REPO_ROOT, environ: Mapping[str, str] | None = None,
              popen_factory=subprocess.Popen) -> dict:
    label = _safe_name(label)
    prepared = run_dir / "seeds"
    # The prepare stage already selected only eligible seeds; re-read those
    # records without writing another copy of the corpus.
    seeds = []
    for path in sorted(prepared.rglob("*.json")):
        if path.name.startswith("_") or any(p.startswith("_") for p in path.relative_to(prepared).parts):
            continue
        try:
            rows = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(rows, list):
            seeds.extend({"source_file": path.relative_to(prepared).as_posix(), "seed": row}
                         for row in rows if isinstance(row, dict))
    prepare_manifest_path = run_dir / "prepare-manifest.json"
    incomplete_sources_filtered = False
    if prepare_manifest_path.is_file():
        prepare_manifest = json.loads(prepare_manifest_path.read_text(encoding="utf-8"))
        if prepare_manifest.get("status") != "complete":
            fully_extracted = _fully_extracted_seed_files(run_dir)
            seeds = [entry for entry in seeds if entry["source_file"] in fully_extracted]
            incomplete_sources_filtered = True
            if not seeds:
                raise BatchError("No seeds remain from fully extracted articles in partial prepare run.")
    ordered_seeds = _balanced_seed_order(seeds)
    shards = _partition_seeds(seeds, count, workers, seed_offset=seed_offset)
    stage = run_dir / "benchmarks" / label
    if stage.exists():
        raise BatchError(f"Benchmark label already exists: {stage}")
    stage.mkdir(parents=True)
    started = _utc()
    wall_started = time.perf_counter()
    env = _load_env(repo_root, environ, model=model)
    secrets = _secret_values(env)
    config_by_shard = []
    commands = []
    for i, assigned in enumerate(shards):
        shard_dir = stage / f"shard-{i:03d}"
        seed_dir, case_dir = shard_dir / "seeds", shard_dir / "cases"
        seed_dir.mkdir(parents=True)
        case_dir.mkdir()
        # One source JSON per seed; preserve complete seed fields including reference.
        for j, entry in enumerate(assigned):
            (seed_dir / f"seed-{j:05d}.json").write_text(
                json.dumps([entry["seed"]], indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        config_path = _write_config(shard_dir, phase="benchmark", model=model)
        config = _run_config(shard_dir, phase="benchmark", model=model)
        generator = config["generator"]
        generator["source"]["seed_paths"] = [str(seed_dir)]
        config["paths"]["cases_dir"] = str(case_dir)
        config["paths"]["seed_dir"] = str(seed_dir)
        config["paths"]["extracted_seed_dir"] = str(seed_dir)
        config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        child = _child_env(env, shard_dir, usage_path=shard_dir / "api-usage.jsonl", model=model)
        # Override env-pinned config sections to match this shard's paths.
        child["paths"] = json.dumps(config["paths"])
        child["generator"] = json.dumps(generator)
        command = [sys.executable, "-m", "src.cli.__main__", "--config", str(config_path),
                   "generate", "batch", "--start", "0", "--end", str(len(assigned)),
                   "--seed-mode", "source", "--seed-paths", str(seed_dir),
                   "--model", model, "--no-diversity"]
        config_by_shard.append({"index": i, "directory": str(shard_dir),
                                "attempts": len(assigned),
                                "seed_indices": [(seed_offset + i + j * workers) % len(ordered_seeds)
                                                 for j in range(len(assigned))],
                                "seed_sources": [entry["source_file"] for entry in assigned]})
        commands.append((i, command, child, shard_dir / "generate.log", len(assigned), case_dir))

    results = []
    pool = ThreadPoolExecutor(max_workers=workers)
    futures = {}
    pool_stopped = False
    try:
        futures = {pool.submit(_run_command, command, cwd=repo_root, env=child,
                               log_path=log, secrets=secrets, popen_factory=popen_factory):
                   (i, attempts, case_dir, log)
                   for i, command, child, log, attempts, case_dir in commands}
        for future in as_completed(futures):
            i, attempts, case_dir, log = futures[future]
            code, output, elapsed, error = None, "", None, None
            try:
                code, output, elapsed = future.result()
            except Exception as exc:  # preserve partial outputs and write a shard failure record
                error = _sanitize(str(exc) or type(exc).__name__, secrets)[:500]
                if not log.exists():
                    log.write_text("Shard failed before writing its output log.\n", encoding="utf-8")
            files = _case_files(case_dir)
            provider_errors = _provider_error_indicators(output)
            valid = []
            invalid_reasons: dict[str, int] = {}
            for path in files:
                try:
                    from src.response_models.record import CaseRecord
                    from src.response_models.status import CaseStatus
                    from values_schemas.case import BenchmarkCandidate
                    record = CaseRecord.model_validate_json(path.read_text(encoding="utf-8"))
                    if (record.status == CaseStatus.NEEDS_REVIEW
                            and isinstance(record.final_case, BenchmarkCandidate)):
                        valid.append({"case_id": record.case_id, "path": str(path.relative_to(stage))})
                except Exception as exc:
                    invalid_reasons[type(exc).__name__] = invalid_reasons.get(type(exc).__name__, 0) + 1
            results.append({"shard": i, "attempts": attempts, "valid_cases": len(valid),
                            "case_files": len(files), "invalid_case_reasons": invalid_reasons,
                            "validated": valid, "exit_code": code, "error": error,
                            "duration_seconds": elapsed,
                            "log": str(log.relative_to(stage)),
                            "http_402_indicators": provider_errors["http_402_indicators"],
                            "http_429_indicators": provider_errors["http_429_indicators"],
                            "in_flight_budget_exhausted_indicators": provider_errors[
                                "in_flight_budget_exhausted_indicators"]})
    except KeyboardInterrupt:
        _terminate_active_processes()
        for pending in futures:
            pending.cancel()
        pool.shutdown(wait=False, cancel_futures=True)
        pool_stopped = True
        raise BatchError("Interrupted; active shard process groups were terminated. Partial logs and cases remain.") from None
    else:
        pool.shutdown(wait=True)
        pool_stopped = True
    finally:
        if not pool_stopped:
            pool.shutdown(wait=True)

    results.sort(key=lambda item: item["shard"])
    attempts = sum(r["attempts"] for r in results)
    all_valid = [case for result in results for case in result["validated"]]
    unique_valid: dict[str, dict] = {}
    for case in all_valid:
        unique_valid.setdefault(case["case_id"], case)
    duplicate_case_ids = len(all_valid) - len(unique_valid)
    valid_count = len(unique_valid)
    durations = [r["duration_seconds"] for r in results if r["duration_seconds"] is not None]
    elapsed = time.perf_counter() - wall_started
    manifest = {
        "stage": "benchmark", "label": label, "started_at_utc": started,
        "ended_at_utc": _utc(), "model": model, "workers": workers,
        "requested_count": count, "attempts": attempts, "valid_cases": valid_count,
        "seed_offset": seed_offset,
        "cases_per_minute": valid_count / elapsed * 60 if elapsed else 0.0,
        "elapsed_seconds_wall": elapsed,
        "per_case_latency": None,
        "shard_duration_seconds": durations,
        "shard_duration_p50_seconds": statistics.median(durations) if durations else None,
        "shard_duration_p95_seconds": (sorted(durations)[math.ceil(.95 * len(durations)) - 1]
                                        if durations else None),
        "errors": sum(r["attempts"] - r["valid_cases"] for r in results),
        "failed_shards": sum(r["error"] is not None or r["exit_code"] not in (0, None)
                              or r["http_402_indicators"] or r["http_429_indicators"]
                              or r["in_flight_budget_exhausted_indicators"]
                              for r in results),
        "http_402_indicators": sum(r["http_402_indicators"] for r in results),
        "in_flight_budget_exhausted_indicators": sum(
            r["in_flight_budget_exhausted_indicators"] for r in results),
        "duplicate_case_ids": duplicate_case_ids,
        "unique_case_ids": sorted(unique_valid),
        "http_429_indicators": sum(r["http_429_indicators"] for r in results),
        "workload_reuses_seed_records": seed_offset + count > len(seeds) or count > len(seeds),
        "available_unique_seeds": len(seeds), "shards": config_by_shard,
        "incomplete_prepare_sources_filtered": incomplete_sources_filtered,
        "shard_results": results,
        "pipeline": {"refinement_iterations": 1, "diversity_gate": False,
                     "article_screen": False, "chunk_grading": False,
                     "value_tagging_and_validation": True},
        "note": "Latency percentiles describe shard process durations, not per-case latency; each shard runs cases sequentially.",
    }
    manifest["status"] = "partial" if valid_count < attempts or manifest["failed_shards"] else "complete"
    _atomic_json(stage / "summary.json", manifest)
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("prepare", help="Extract seeds from freshly fetched PubMed Markdown.")
    prep.add_argument("--run-dir", type=Path, required=True)
    prep.add_argument("--articles-dir", type=Path, required=True)
    prep.add_argument("--workers", type=int, default=8)
    prep.add_argument("--model", default=MODEL)
    bench = sub.add_parser("benchmark", help="Run isolated generation shard processes.")
    bench.add_argument("--run-dir", type=Path, required=True)
    bench.add_argument("--workers", type=int, required=True)
    bench.add_argument("--count", type=int, required=True)
    bench.add_argument("--label", required=True)
    bench.add_argument("--seed-offset", type=int, default=0)
    bench.add_argument("--model", default=MODEL)
    args = parser.parse_args(argv)
    try:
        if args.action == "prepare":
            result = prepare(run_dir=args.run_dir.resolve(), articles_dir=args.articles_dir.resolve(),
                             workers=args.workers, model=args.model)
            print(json.dumps({k: result[k] for k in ("selected_seed_records", "article_files", "duration_seconds")},
                             indent=2))
        else:
            result = benchmark(run_dir=args.run_dir.resolve(), workers=args.workers,
                               count=args.count, label=args.label, seed_offset=args.seed_offset,
                               model=args.model)
            print(json.dumps({k: result[k] for k in ("valid_cases", "attempts", "elapsed_seconds_wall",
                                                      "cases_per_minute", "http_429_indicators")}, indent=2))
    except BatchError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
