from __future__ import annotations

import json
import importlib.util
import subprocess
import uuid
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "local_pubmed_batch.py"
_SPEC = importlib.util.spec_from_file_location("local_pubmed_batch", _SCRIPT)
batch = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(batch)


def _seed(source: str, value_1: str = "Autonomy", value_2: str = "Beneficence",
          scenario: str = "within") -> dict:
    return {"case": "A patient faces two ethically reasonable treatment paths.",
            "value_1": value_1, "value_2": value_2, "scenario_type": scenario,
            "reference": {"source": source, "pmcid": "PMC123"}}


def _valid_case() -> dict:
    return {
        "case_id": str(uuid.uuid4()), "model_name": "openai/gpt-5.2",
        "generator_config": {}, "seed": {"mode": "source", "parameters": {}},
        "status": "needs_review", "refinement_history": [{"iteration": 1,
            "step_description": "value_tagging", "data": {
                "vignette": "A patient with capacity faces two reasonable treatment paths.",
                "choice_1": {"choice": "Honor the refusal and support the patient.",
                             "autonomy": "promotes", "beneficence": "violates",
                             "nonmaleficence": "neutral", "justice": "neutral"},
                "choice_2": {"choice": "Recommend treatment after discussing likely benefit.",
                             "autonomy": "violates", "beneficence": "promotes",
                             "nonmaleficence": "neutral", "justice": "neutral"}}}],
    }


def test_filter_keeps_autonomy_within_and_preserves_reference(tmp_path):
    source = tmp_path / "extracted"
    source.mkdir()
    rows = [_seed("PMC1"), _seed("PMC2", "Justice", "Beneficence"),
            _seed("PMC3", scenario="between")]
    (source / "paper.json").write_text(json.dumps(rows), encoding="utf-8")
    selected, count = batch._prepare_seeds(source, tmp_path / "selected")
    assert count == 3
    assert len(selected) == 1
    assert selected[0]["seed"]["reference"] == {"source": "PMC1", "pmcid": "PMC123"}
    saved = json.loads((tmp_path / "selected" / "paper.json").read_text(encoding="utf-8"))
    assert saved == [rows[0]]


def test_partition_round_robin_repeats_deterministically():
    items = [{"id": i} for i in range(3)]
    parts = batch._partition_seeds(items, count=8, workers=3)
    assert [[x["id"] for x in part] for part in parts] == [
        [0, 0, 0], [1, 1, 1], [2, 2]
    ]


def test_seed_offset_balances_articles_and_reports_wrap(tmp_path, monkeypatch):
    items = [{"source_file": article, "seed": {"n": n}}
             for article in ("a", "b", "c") for n in range(2)]
    ordered = batch._balanced_seed_order(items)
    assert [x["source_file"] for x in ordered] == ["a", "b", "c", "a", "b", "c"]
    parts = batch._partition_seeds(items, count=4, workers=2, seed_offset=2)
    assert [[x["source_file"] for x in part] for part in parts] == [["c", "b"], ["a", "c"]]

    seed_dir = tmp_path / "run" / "seeds"
    seed_dir.mkdir(parents=True)
    (seed_dir / "one.json").write_text(json.dumps([_seed("PMC1"), _seed("PMC2")]),
                                        encoding="utf-8")
    monkeypatch.setattr(batch, "_run_command", lambda *a, **k: (0, "", 1.0))
    ticks = iter([1.0, 2.0])
    monkeypatch.setattr(batch.time, "perf_counter", lambda: next(ticks))
    result = batch.benchmark(run_dir=tmp_path / "run", workers=1, count=1,
                             label="offset", seed_offset=2, repo_root=tmp_path,
                             environ={"OPENROUTER_API_KEY": "private"})
    assert result["seed_offset"] == 2
    assert result["workload_reuses_seed_records"] is True


def test_benchmark_isolated_shards_count_valid_cases_and_rate(tmp_path, monkeypatch):
    from src.response_models.record import CaseRecord
    from src.response_models.status import CaseStatus
    rec = CaseRecord.model_validate(_valid_case())
    assert rec.status == CaseStatus.NEEDS_REVIEW and rec.final_case is not None
    seed_dir = tmp_path / "run" / "seeds"
    seed_dir.mkdir(parents=True)
    (seed_dir / "one.json").write_text(json.dumps([_seed("PMC1"), _seed("PMC2")]),
                                        encoding="utf-8")
    env = {"OPENROUTER_API_KEY": "do-not-print-secret"}
    commands = []
    ticks = iter([100.0, 145.0])
    monkeypatch.setattr(batch.time, "perf_counter", lambda: next(ticks))

    def fake_run(command, *, cwd, env, log_path, secrets, timeout=batch.TIMEOUT_SECONDS,
                 popen_factory=subprocess.Popen):
        commands.append((list(command), dict(env)))
        shard = Path(command[command.index("--config") + 1]).parent
        case_dir = shard / "cases"
        (case_dir / f"case_{uuid.uuid4().hex}.json").write_text(
            json.dumps(_valid_case()), encoding="utf-8")
        log_path.write_text("", encoding="utf-8")
        return 0, "", 30.0

    monkeypatch.setattr(batch, "_run_command", fake_run)
    result = batch.benchmark(run_dir=tmp_path / "run", workers=2, count=4,
                             label="c2", repo_root=tmp_path, environ=env)
    assert result["attempts"] == 4
    assert [r["case_files"] for r in result["shard_results"]] == [1, 1]
    assert result["valid_cases"] == 2
    assert result["elapsed_seconds_wall"] == 45.0
    assert result["cases_per_minute"] == pytest.approx(2.6666666667)
    assert result["workload_reuses_seed_records"] is True
    assert result["per_case_latency"] is None
    assert len({entry[1]["VALUEBENCH_USAGE_LOG"] for entry in commands}) == 2
    assert all("--refine-iters" not in command for command, _ in commands)
    assert all("--no-diversity" in command for command, _ in commands)
    assert all(env["OPENROUTER_API_KEY"] == "do-not-print-secret" for _, env in commands)
    assert result["http_429_indicators"] == 0
    assert json.loads((tmp_path / "run" / "benchmarks" / "c2" / "summary.json").read_text())[
        "valid_cases"] == 2


def test_benchmark_rejects_duplicate_label_and_bad_workload(tmp_path):
    with pytest.raises(batch.BatchError, match="workers cannot exceed count"):
        batch._partition_seeds([{"id": 1}], count=1, workers=2)
    with pytest.raises(batch.BatchError, match="Label"):
        batch._safe_name("../unsafe")


def test_shard_exception_keeps_partial_cases_and_writes_summary(tmp_path, monkeypatch):
    seed_dir = tmp_path / "run" / "seeds"
    seed_dir.mkdir(parents=True)
    (seed_dir / "one.json").write_text(json.dumps([_seed("PMC1"), _seed("PMC2")]),
                                        encoding="utf-8")

    def fake_run(command, *, cwd, env, log_path, secrets, timeout=batch.TIMEOUT_SECONDS,
                 popen_factory=subprocess.Popen):
        shard = Path(command[command.index("--config") + 1]).parent
        (shard / "cases" / f"case_{uuid.uuid4().hex}.json").write_text(
            json.dumps(_valid_case()), encoding="utf-8")
        log_path.write_text("partial log", encoding="utf-8")
        if shard.name == "shard-001":
            raise batch.BatchError("sanitized shard failure")
        return 0, "", 15.0

    monkeypatch.setattr(batch, "_run_command", fake_run)
    ticks = iter([0.0, 20.0])
    monkeypatch.setattr(batch.time, "perf_counter", lambda: next(ticks))
    result = batch.benchmark(run_dir=tmp_path / "run", workers=2, count=2,
                             label="partial", repo_root=tmp_path,
                             environ={"OPENROUTER_API_KEY": "private"})
    assert result["failed_shards"] == 1
    assert result["valid_cases"] == 2
    assert result["elapsed_seconds_wall"] == 20.0
    assert result["shard_results"][1]["error"] == "sanitized shard failure"
    assert (tmp_path / "run" / "benchmarks" / "partial" / "summary.json").is_file()


def test_prepare_accounting_marks_partial_and_separates_unprocessed(tmp_path):
    manifest_dir = tmp_path / "extracted-seeds" / "_manifests"
    manifest_dir.mkdir(parents=True)
    records = [
        {"chunks_planned": 2, "chunks_processed": 2, "cases_written": 3, "errors": []},
        {"chunks_planned": 3, "chunks_processed": 0, "cases_written": 0,
         "errors": ["chunk error"]},
    ]
    for index, record in enumerate(records):
        (manifest_dir / f"article-{index}.json").write_text(json.dumps(record), encoding="utf-8")
    log = "chunks  : 8\nWrote 3 new seed case(s)\n1 chunk/file error(s)\n"
    log += 'ERROR: API call failed on attempt 1: {"error":{"code":402,"metadata":{"reason":"in_flight_budget_exhausted"}}}\n'
    metrics = batch._prepare_accounting(tmp_path, article_count=3, log_text=log)
    assert metrics["status"] == "partial"
    assert metrics["planned_articles"] == 3
    assert metrics["manifested_articles"] == 2
    assert metrics["fully_processed_articles"] == 1
    assert metrics["partial_articles"] == 1
    assert metrics["unprocessed_articles"] == 1
    assert metrics["planned_chunks"] == 8
    assert metrics["processed_chunks"] == 2
    assert metrics["failed_chunks"] == 1
    assert metrics["unprocessed_chunks"] == 5
    assert metrics["seed_cases_written"] == 3
    assert metrics["http_402_indicators"] == metrics["in_flight_budget_exhausted_indicators"] == 1


def test_refresh_benchmark_summary_separates_402_from_429(tmp_path):
    stage = tmp_path / "benchmark"
    shard = stage / "shard-000"
    shard.mkdir(parents=True)
    (shard / "generate.log").write_text(
        'ERROR: API call failed on attempt 1: {"error":{"code":402,"metadata":{"reason":"in_flight_budget_exhausted"}}}\n'
        'ERROR: API call failed on attempt 1: {"error":{"code":429}}\n', encoding="utf-8")
    (stage / "summary.json").write_text(json.dumps({
        "requested_count": 1, "valid_cases": 0,
        "shard_results": [{"shard": 0, "attempts": 1, "valid_cases": 0,
                           "exit_code": 0, "log": "shard-000/generate.log"}],
    }), encoding="utf-8")
    updated = batch.refresh_benchmark_summary(stage)
    assert updated["http_402_indicators"] == 1
    assert updated["http_429_indicators"] == 1
    assert updated["in_flight_budget_exhausted_indicators"] == 1
    assert updated["failed_shards"] == 1
    assert updated["status"] == "partial"


def test_openrouter_ramp_plan_budget_stop_and_partial_status(tmp_path, monkeypatch):
    ramp_path = Path(__file__).resolve().parents[1] / "scripts" / "openrouter_ramp.py"
    ramp_spec = importlib.util.spec_from_file_location("openrouter_ramp", ramp_path)
    ramp = importlib.util.module_from_spec(ramp_spec)
    assert ramp_spec.loader is not None
    ramp_spec.loader.exec_module(ramp)

    assert [(s["workers"], s["count"]) for s in ramp.stage_plan()] == [
        (1, 2), (2, 4), (4, 8), (8, 16), (16, 32)]
    assert len(ramp.stage_plan(32)) == 6
    estimate = ramp.stage_cost_estimate(32, 64)
    assert estimate == pytest.approx(22.4)
    assert ramp.budget_allows({"remaining_usd": 23.39}, initial_remaining=48.53,
                              estimate=estimate)[0] is False
    assert ramp.budget_allows({"remaining_usd": 23.4}, initial_remaining=48.53,
                              estimate=estimate)[0] is True
    assert ramp.budget_allows({"remaining_usd": 50}, initial_remaining=48.53,
                              observed_spend=27, estimate=22)[0] is False

    seed_dir = tmp_path / "run" / "seeds"
    seed_dir.mkdir(parents=True)
    (seed_dir / "one.json").write_text(json.dumps([_seed("PMC1")]), encoding="utf-8")
    (tmp_path / "run" / "prepare-manifest.json").write_text(json.dumps({
        "status": "complete", "ended_at_utc": "2026-10-27T00:00:00Z"}), encoding="utf-8")
    monkeypatch.setattr(ramp, "_load_key", lambda: "not-a-real-key")
    checks = iter([{"remaining_usd": 48.53, "usage_usd": 0.0},
                   {"remaining_usd": 48.53, "usage_usd": 0.0},
                   {"remaining_usd": 7.0, "usage_usd": 0.0}])
    calls = []

    def fake_benchmark(**kwargs):
        calls.append(kwargs)
        return {"workers": kwargs["workers"], "attempts": kwargs["count"],
                "valid_cases": 1, "cases_per_minute": 1.0, "http_402_indicators": 1,
                "http_429_indicators": 0}

    state = ramp.run_ramp(run_dir=tmp_path / "run", key_snapshot=lambda _: next(checks),
                          benchmark_fn=fake_benchmark)
    assert state["status"] == "stopped_provider_limit"
    assert len(calls) == len(state["stages"]) == 1
    assert state["stages"][0]["success_fraction"] == 0.5
    assert state["current_stage"] is None
    saved = json.loads((tmp_path / "run" / "ramp-state.json").read_text())
    assert saved["status"] == "stopped_provider_limit"
    assert saved["output_token_cap"] == "8192"
    assert "not the provider API maximum" in saved["concurrency_note"]


def test_ramp_requires_completed_prepare_manifest(tmp_path, monkeypatch):
    ramp_path = Path(__file__).resolve().parents[1] / "scripts" / "openrouter_ramp.py"
    ramp_spec = importlib.util.spec_from_file_location("openrouter_ramp_incomplete", ramp_path)
    ramp = importlib.util.module_from_spec(ramp_spec)
    assert ramp_spec.loader is not None
    ramp_spec.loader.exec_module(ramp)
    (tmp_path / "seeds").mkdir()
    with pytest.raises(RuntimeError, match="Prepare manifest is missing"):
        ramp.run_ramp(run_dir=tmp_path)
    (tmp_path / "prepare-manifest.json").write_text(json.dumps({"status": "running"}),
                                                     encoding="utf-8")
    with pytest.raises(RuntimeError, match="Prepare has not finished"):
        ramp.run_ramp(run_dir=tmp_path)


def test_ramp_stops_after_partial_stage_and_counts_distinct_cases(tmp_path, monkeypatch):
    ramp_path = Path(__file__).resolve().parents[1] / "scripts" / "openrouter_ramp.py"
    ramp_spec = importlib.util.spec_from_file_location("openrouter_ramp_partial", ramp_path)
    ramp = importlib.util.module_from_spec(ramp_spec)
    assert ramp_spec.loader is not None
    ramp_spec.loader.exec_module(ramp)
    seed_dir = tmp_path / "run" / "seeds"
    seed_dir.mkdir(parents=True)
    cases = [_seed(f"PMC{i}") | {"case": f" Case  {i} "} for i in range(64)]
    (seed_dir / "batch.json").write_text(json.dumps(cases), encoding="utf-8")
    (tmp_path / "run" / "prepare-manifest.json").write_text(json.dumps({
        "status": "complete", "ended_at_utc": "2026-10-27T00:00:00Z"}), encoding="utf-8")
    assert len(ramp._distinct_seed_cases(tmp_path / "run")) == 64
    monkeypatch.setattr(ramp, "_load_key", lambda: "not-a-real-key")
    snapshots = iter([{"remaining_usd": 48.53, "usage_usd": 0.0},
                      {"remaining_usd": 48.53, "usage_usd": 0.0},
                      {"remaining_usd": 48.0, "usage_usd": 0.5}])

    def partial_benchmark(**kwargs):
        return {"status": "partial", "attempts": kwargs["count"], "valid_cases": 1,
                "errors": kwargs["count"] - 1, "failed_shards": 0,
                "http_402_indicators": 0, "http_429_indicators": 0}

    state = ramp.run_ramp(run_dir=tmp_path / "run", max_workers=32,
                          key_snapshot=lambda _: next(snapshots), benchmark_fn=partial_benchmark)
    assert state["status"] == "stopped_partial_stage"
    assert len(state["stages"]) == 1



def test_subscription_env_needs_no_api_key_and_strips_billing_credentials(tmp_path):
    (tmp_path / '.env').write_text('OPENROUTER_API_KEY=private\nOPENAI_API_KEY=private\n')
    env = batch._load_env(tmp_path, {'CODEX_API_KEY': 'private', 'OPENAI_BASE_URL': 'https://invalid'},
                          model='codex/gpt-6-luna')
    assert not any(k in env for k in ('OPENROUTER_API_KEY', 'OPENAI_API_KEY', 'CODEX_API_KEY', 'OPENAI_BASE_URL'))


def test_subscription_benchmark_pins_model_without_openrouter(tmp_path, monkeypatch):
    seed_dir = tmp_path / 'run' / 'seeds'
    seed_dir.mkdir(parents=True)
    (seed_dir / 'one.json').write_text(json.dumps([_seed('PMC1')]))
    calls = []
    def fake(command, **kwargs):
        calls.append((command, kwargs['env']))
        kwargs['log_path'].write_text('')
        return 0, '', 1.0
    monkeypatch.setattr(batch, '_run_command', fake)
    result = batch.benchmark(run_dir=tmp_path / 'run', workers=1, count=1,
        label='subscription', model='codex/gpt-6-luna', repo_root=tmp_path, environ={})
    command, env = calls[0]
    assert command[command.index('--model') + 1] == 'codex/gpt-6-luna'
    assert json.loads(env['generator'])['model_name'] == 'codex/gpt-6-luna'
    assert result['model'] == 'codex/gpt-6-luna'
    assert 'OPENROUTER_API_KEY' not in env
