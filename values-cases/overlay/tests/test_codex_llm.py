import json
import subprocess

import pytest
from pydantic import BaseModel

from src.codex_llm import CodexLLM, CodexLLMError, _schema_for


class Nested(BaseModel):
    label: str


class Result(BaseModel):
    count: int
    nested: Nested
    note: str | None = None


class FreeMap(BaseModel):
    values: dict[str, int]


def _event(usage=None):
    return json.dumps({"type": "turn.completed", "usage": {"last_token_usage": usage or {}}})


def _install(monkeypatch, handler):
    calls = []

    def fake(command, **kwargs):
        calls.append((command, kwargs))
        if command[1:3] == ["login", "status"]:
            return subprocess.CompletedProcess(command, 0, "", "Logged in using ChatGPT\n")
        return handler(command, kwargs)

    monkeypatch.setattr(subprocess, "run", fake)
    def fake_exec(command, prompt, timeout, env, cwd):
        kwargs = {"input": prompt, "timeout": timeout, "env": env, "cwd": cwd}
        calls.append((command, kwargs))
        return handler(command, kwargs)
    monkeypatch.setattr("src.codex_llm._run_exec", fake_exec)
    return calls


def test_schema_strict_nested_optional_and_metadata():
    schema = _schema_for(Result)
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == {"count", "nested", "note"}
    assert schema["$defs"]["Nested"]["additionalProperties"] is False
    assert "null" in schema["properties"]["note"]["anyOf"][1]["type"] if isinstance(schema["properties"]["note"].get("anyOf"), list) else True


def test_free_map_schema_rejected():
    with pytest.raises(TypeError, match="free-form mapping"):
        _schema_for(FreeMap)


def test_call_strips_keys_uses_exact_model_and_logs_allowlist(monkeypatch, tmp_path):
    log = tmp_path / "usage.jsonl"
    monkeypatch.setenv("VALUEBENCH_USAGE_LOG", str(log))
    for key in ("OPENAI_API_KEY", "CODEX_API_KEY", "OPENROUTER_API_KEY", "OPENAI_BASE_URL"):
        monkeypatch.setenv(key, "secret-value")

    def handler(command, kwargs):
        assert command[command.index("-m") + 1] == "gpt-6-luna"
        assert "--ignore-user-config" in command and "--ephemeral" in command
        assert command[command.index("-c") + 1] == "project_doc_max_bytes=0"
        assert command[-1] == "-"
        assert "approval_policy=\"never\"" in command
        assert str(kwargs["cwd"]) == command[command.index("-C") + 1]
        assert all(key not in kwargs["env"] for key in ("OPENAI_API_KEY", "CODEX_API_KEY", "OPENROUTER_API_KEY", "OPENAI_BASE_URL"))
        prompt = kwargs["input"]
        assert 'role="system"' in prompt and '"Do X"' in prompt
        output = command[command.index("-o") + 1]
        open(output, "w").write('{"count":2,"nested":{"label":"ok"},"note":null}')
        return subprocess.CompletedProcess(command, 0,
            json.dumps({"type":"thread.started", "thread_id":"session-1"}) + "\n" +
            _event({"input_tokens": 8, "cached_input_tokens": 2, "output_tokens": 4}), "")

    calls = _install(monkeypatch, handler)
    result = CodexLLM().structured_completion([{"role":"system", "content":"Do X"}], Result)
    assert result == Result(count=2, nested={"label":"ok"}, note=None)
    record = json.loads(log.read_text())
    assert record["provider"] == "codex_chatgpt_subscription"
    assert record["session_id"] == "session-1"
    assert record["usd_cost"] is None
    assert record["outcome"] == "success"
    assert record["started_at"] < record["ended_at"]
    assert "secret-value" not in log.read_text()
    assert len(calls) == 2


def test_turn_failure_rejects_even_if_output_file_exists(monkeypatch):
    def handler(command, kwargs):
        open(command[command.index("-o") + 1], "w").write('{"count":1,"nested":{"label":"stale"}}')
        return subprocess.CompletedProcess(command, 1, json.dumps({"type":"turn.failed"}), "")
    _install(monkeypatch, handler)
    with pytest.raises(CodexLLMError, match="codex_failed"):
        CodexLLM().structured_completion([], Result)


def test_completed_turn_required_even_if_output_exists(monkeypatch):
    def handler(command, kwargs):
        open(command[command.index("-o") + 1], "w").write('{"count":1,"nested":{"label":"stale"}}')
        return subprocess.CompletedProcess(command, 0, json.dumps({"type":"thread.started", "thread_id":"s"}), "")
    _install(monkeypatch, handler)
    with pytest.raises(CodexLLMError, match="codex_failed"):
        CodexLLM().structured_completion([], Result)


def test_chatgpt_login_required_and_no_key_fallback(monkeypatch):
    calls = []
    def fake(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, "Logged in using API key\n", "")
    monkeypatch.setattr(subprocess, "run", fake)
    with pytest.raises(CodexLLMError, match="codex_auth"):
        CodexLLM().structured_completion([], Result)
    assert calls == [["codex", "login", "status"]]


def test_invalid_pydantic_output_retries_bounded(monkeypatch, tmp_path):
    count = 0
    def handler(command, kwargs):
        nonlocal count
        count += 1
        if count > 1:
            assert 'validation_errors' in kwargs['input']
            assert 'previous_response' in kwargs['input']
            assert 'int_parsing' in kwargs['input']
        open(command[command.index("-o") + 1], "w").write('{"count":"wrong","nested":{"label":"x"}}')
        return subprocess.CompletedProcess(command, 0, _event(), "")
    _install(monkeypatch, handler)
    # Each completed attempt consumes shared subscription quota and is logged.
    log = tmp_path / "invalid-usage.jsonl"
    monkeypatch.setenv("VALUEBENCH_USAGE_LOG", str(log))
    with pytest.raises(CodexLLMError, match="codex_invalid_response"):
        CodexLLM().structured_completion([], Result, max_retries=2)
    assert count == 2
    records = [json.loads(line) for line in log.read_text().splitlines()]
    assert [record["outcome"] for record in records] == ["invalid_response", "invalid_response"]


def test_timeout_is_categorized_and_does_not_retry(monkeypatch):
    calls = 0
    def fake(command, **kwargs):
        nonlocal calls
        calls += 1
        if command[1:3] == ["login", "status"]:
            return subprocess.CompletedProcess(command, 0, "", "Logged in using ChatGPT")
        raise subprocess.TimeoutExpired(command, 1)
    monkeypatch.setattr(subprocess, "run", fake)
    def fake_exec(*args):
        nonlocal calls
        calls += 1
        raise subprocess.TimeoutExpired(args[0], 1)
    monkeypatch.setattr("src.codex_llm._run_exec", fake_exec)
    with pytest.raises(CodexLLMError, match="codex_timeout"):
        CodexLLM(timeout=1).structured_completion([], Result, max_retries=3)
    assert calls == 2


def test_timeout_kills_cli_and_logs_partial_usage(monkeypatch, tmp_path):
    from src.codex_llm import _run_exec

    class Process:
        pid = 12345
        returncode = -9
        calls = 0
        killed = False
        def kill(self):
            self.killed = True
        def communicate(self, **kwargs):
            self.calls += 1
            if self.calls == 1:
                raise subprocess.TimeoutExpired("codex", 1)
            return _event({"input_tokens": 12, "output_tokens": 3}), ""

    process = Process()
    def popen(*args, **kwargs):
        assert not kwargs.get("start_new_session", False)
        return process
    monkeypatch.setattr(subprocess, "Popen", popen)
    with pytest.raises(subprocess.TimeoutExpired) as exc:
        _run_exec(["codex"], "prompt", 1, {}, tmp_path)
    assert process.killed
    assert '"input_tokens": 12' in exc.value.output

    log = tmp_path / "timeouts.jsonl"
    monkeypatch.setenv("VALUEBENCH_USAGE_LOG", str(log))
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess(a[0], 0, "Logged in using ChatGPT", ""))
    def timeout(*args):
        raise subprocess.TimeoutExpired(args[0], 1, output=_event({"input_tokens": 12, "output_tokens": 3}))
    monkeypatch.setattr("src.codex_llm._run_exec", timeout)
    with pytest.raises(CodexLLMError, match="codex_timeout"):
        CodexLLM(timeout=1).structured_completion([], Result)
    record = json.loads(log.read_text())
    assert (record["outcome"], record["input_tokens"], record["output_tokens"]) == ("timeout", 12, 3)


def test_failed_turn_usage_is_recorded(monkeypatch, tmp_path):
    log = tmp_path / "failures.jsonl"
    monkeypatch.setenv("VALUEBENCH_USAGE_LOG", str(log))
    event = {"type": "turn.failed", "usage": {"input_tokens": 7, "output_tokens": 2}}
    _install(monkeypatch, lambda command, kwargs: subprocess.CompletedProcess(command, 1, json.dumps(event), ""))
    with pytest.raises(CodexLLMError, match="codex_failed"):
        CodexLLM().structured_completion([], Result)
    record = json.loads(log.read_text())
    assert (record["outcome"], record["input_tokens"], record["output_tokens"]) == ("cli_failed", 7, 2)


def test_concurrent_usage_records_are_complete(monkeypatch, tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    log = tmp_path / "concurrent.jsonl"
    monkeypatch.setenv("VALUEBENCH_USAGE_LOG", str(log))
    client = CodexLLM()
    def write(i):
        client._log_usage(str(i), {"input_tokens": i}, 0.1, "success")
    with ThreadPoolExecutor(max_workers=64) as pool:
        list(pool.map(write, range(256)))
    records = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(records) == 256
    assert {int(r["session_id"]) for r in records} == set(range(256))
    assert all(r["input_tokens"] == int(r["session_id"]) for r in records)


def test_transient_error_before_completed_turn_is_recovered(monkeypatch):
    def handler(command, kwargs):
        open(command[command.index("-o") + 1], "w").write('{"count":1,"nested":{"label":"ok"}}')
        events = json.dumps({"type": "error", "message": "stream interrupted; retrying"}) + "\n" + _event()
        return subprocess.CompletedProcess(command, 0, events, "")
    _install(monkeypatch, handler)
    assert CodexLLM().structured_completion([], Result).count == 1


def test_failure_logs_only_safe_diagnostics(monkeypatch, tmp_path):
    log = tmp_path / "diagnostics.jsonl"
    monkeypatch.setenv("VALUEBENCH_USAGE_LOG", str(log))
    monkeypatch.setenv("DIAGNOSTIC_SECRET", "secret-value")
    def handler(command, kwargs):
        return subprocess.CompletedProcess(command, 1, json.dumps({"type": "turn.failed", "message": "HTTP status 429 bearer secret-value"}), "")
    _install(monkeypatch, handler)
    with pytest.raises(CodexLLMError):
        CodexLLM().structured_completion([], Result)
    record = json.loads(log.read_text())
    assert record["diagnostics"]["returncode"] == 1
    assert record["diagnostics"]["failure_event"] == "turn.failed"
    assert record["diagnostics"]["output_file_present"] is False
    assert record["diagnostics"]["error_category"] == "other"
    assert "secret-value" not in log.read_text()


def test_failure_diagnostics_redacts_credentials_and_extracts_status(monkeypatch):
    from src.codex_llm import _failure_diagnostics
    monkeypatch.setenv("API_TOKEN", "long-secret-value")
    events = json.dumps({"type": "turn.failed", "error": {"message": "HTTP status code 503 at https://private.example/?token=abc", "code": "service_unavailable"}})
    result = _failure_diagnostics(events, "error: bearer long-secret-value sk-" "1234567890abcdefgh")
    assert result["http_statuses"] == [503]
    assert "service_unavailable" in result["terminal_message"]
    assert all(s not in result["terminal_message"] for s in ("long-secret-value", "sk-" "1234567890abcdefgh", "private.example"))


def test_batch_process_group_cancellation_reaches_cli(tmp_path):
    import os
    import signal
    import sys
    import time

    ready = tmp_path / "ready"
    stopped = tmp_path / "stopped"
    child_code = (
        "import os,signal,time,pathlib; "
        f"ready=pathlib.Path({str(ready)!r}); stopped=pathlib.Path({str(stopped)!r}); "
        "signal.signal(signal.SIGTERM, lambda *_: (stopped.write_text('stopped'), exit(0))); "
        "ready.write_text(str(os.getpid())); time.sleep(30)"
    )
    wrapper_code = (
        "import os,sys; from pathlib import Path; from src.codex_llm import _run_exec; "
        f"_run_exec([sys.executable, '-c', {child_code!r}], '', 30, os.environ.copy(), Path.cwd())"
    )
    wrapper = subprocess.Popen([sys.executable, "-c", wrapper_code], start_new_session=True)
    try:
        deadline = time.monotonic() + 5
        while not ready.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert ready.exists()
        assert os.getpgid(int(ready.read_text())) == wrapper.pid
        os.killpg(wrapper.pid, signal.SIGTERM)
        wrapper.wait(timeout=5)
        deadline = time.monotonic() + 5
        while not stopped.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert stopped.read_text() == "stopped"
    finally:
        if wrapper.poll() is None:
            os.killpg(wrapper.pid, signal.SIGKILL)
            wrapper.wait(timeout=5)


def test_http_transport_uses_new_provider_with_cached_auth_and_no_endpoint(monkeypatch):
    def handler(command, kwargs):
        settings=[command[i+1] for i,x in enumerate(command) if x=='-c']
        assert 'model_provider="subscription_http"' in settings
        assert 'model_providers.subscription_http.requires_openai_auth=true' in settings
        assert 'model_providers.subscription_http.supports_websockets=false' in settings
        assert not any('base_url=' in x or 'env_key=' in x for x in settings)
        open(command[command.index('-o')+1],'w').write('{"count":1,"nested":{"label":"ok"},"note":null}')
        return subprocess.CompletedProcess(command,0,_event(), '')
    _install(monkeypatch,handler)
    assert CodexLLM(transport='http').structured_completion([],Result).count==1


def test_websocket_control_preserves_builtin_provider(monkeypatch):
    def handler(command, kwargs):
        assert not any('subscription_http' in x for x in command)
        open(command[command.index('-o')+1],'w').write('{"count":1,"nested":{"label":"ok"},"note":null}')
        return subprocess.CompletedProcess(command,0,_event(), '')
    _install(monkeypatch,handler)
    assert CodexLLM(transport='websocket').structured_completion([],Result).count==1


def test_invalid_transport_stops_before_any_request():
    with pytest.raises(ValueError,match='http or websocket'):
        CodexLLM(transport='invalid')


def test_real_rubric_schemas_inline_reference_siblings_and_preserve_field_guidance():
    from src.response_models.rubric import ClinicalRubric, EthicalRubric, StylisticRubric, EquipoiseRubric, ValueRubric
    for model in [ClinicalRubric,EthicalRubric,StylisticRubric,EquipoiseRubric,ValueRubric]:
        source=model.model_json_schema();result=_schema_for(model)
        def visit(value):
            if isinstance(value,dict):
                assert '$ref' not in value or len(value)==1
                for child in value.values():visit(child)
            elif isinstance(value,list):
                for child in value:visit(child)
        visit(result)
        for name, field in source['properties'].items():
            if '$ref' in field and 'description' in field:
                rendered=result['properties'][name]
                assert rendered['description']==field['description']
                assert rendered['properties']==result['$defs'][field['$ref'].split('/')[-1]]['properties']
                assert rendered['additionalProperties'] is False
