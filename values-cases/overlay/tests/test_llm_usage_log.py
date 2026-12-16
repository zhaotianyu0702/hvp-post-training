import json
from types import SimpleNamespace

import litellm
import pytest

from src import llm


@pytest.fixture(autouse=True)
def isolated_output_cap(monkeypatch):
    monkeypatch.delenv("VALUEBENCH_MAX_OUTPUT_TOKENS", raising=False)


def _fake_response():
    return SimpleNamespace(
        id="gen-test-123",
        model="openai/gpt-5.2",
        created=1_798_000_000,
        choices=[SimpleNamespace(message=SimpleNamespace(content="PRIVATE RESPONSE"))],
        usage=SimpleNamespace(
            prompt_tokens=11,
            completion_tokens=7,
            total_tokens=18,
            prompt_tokens_details=SimpleNamespace(cached_tokens=3),
            completion_tokens_details=SimpleNamespace(reasoning_tokens=2),
            cost=None,
        ),
        _hidden_params={"response_cost": "0.0042"},
    )


def test_usage_wrapper_is_off_by_default(monkeypatch, tmp_path):
    monkeypatch.delenv("VALUEBENCH_USAGE_LOG", raising=False)
    original = litellm.completion
    llm._install_usage_wrapper(litellm)
    assert litellm.completion is original


def test_usage_wrapper_logs_allowlisted_metadata_and_passes_through(monkeypatch, tmp_path):
    path = tmp_path / "api-usage.jsonl"
    monkeypatch.setenv("VALUEBENCH_USAGE_LOG", str(path))
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-" "or-secret-test-key")
    response = _fake_response()
    calls = []

    def completion(*args, **kwargs):
        calls.append((args, kwargs))
        return response

    monkeypatch.setattr(litellm, "completion", completion)
    llm._install_usage_wrapper(litellm)
    wrapped = litellm.completion
    llm._install_usage_wrapper(litellm)
    assert litellm.completion is wrapped  # installing twice is idempotent

    args = ("openrouter/openai/gpt-5.2", [{"role": "user", "content": "PRIVATE PROMPT"}])
    kwargs = {"api_key": "sk-" "or-secret-test-key", "temperature": 0.2}
    assert litellm.completion(*args, **kwargs) is response
    assert calls == [(args, kwargs)]

    record = json.loads(path.read_text(encoding="utf-8"))
    assert record == {
        "id": "gen-test-123",
        "model": "openai/gpt-5.2",
        "created": 1_798_000_000,
        "usage": {
            "prompt_tokens": 11,
            "completion_tokens": 7,
            "total_tokens": 18,
            "reasoning_tokens": 2,
            "cached_tokens": 3,
        },
        "response_cost_estimate_usd": 0.0042,
        "response_cost_source": "litellm_response_cost",
    }
    contents = path.read_text(encoding="utf-8")
    assert "PRIVATE PROMPT" not in contents
    assert "PRIVATE RESPONSE" not in contents
    assert "sk-" "or-secret-test-key" not in contents


def test_usage_wrapper_skips_streams(monkeypatch, tmp_path):
    path = tmp_path / "api-usage.jsonl"
    monkeypatch.setenv("VALUEBENCH_USAGE_LOG", str(path))
    monkeypatch.setattr(litellm, "completion", lambda *args, **kwargs: iter(["chunk"]))
    llm._install_usage_wrapper(litellm)
    assert list(litellm.completion("model", [], stream=True)) == ["chunk"]
    assert not path.exists()


def test_output_cap_is_opt_in_and_preserves_smaller_limits(monkeypatch):
    monkeypatch.delenv("VALUEBENCH_USAGE_LOG", raising=False)
    monkeypatch.setenv("VALUEBENCH_MAX_OUTPUT_TOKENS", "8192")
    calls = []
    monkeypatch.setattr(litellm, "completion", lambda **kwargs: calls.append(kwargs))
    llm._install_usage_wrapper(litellm)
    litellm.completion(model="test")
    litellm.completion(model="test", max_tokens=16)
    litellm.completion(model="test", max_completion_tokens=64000)
    assert calls == [{"model": "test", "max_tokens": 8192},
                     {"model": "test", "max_tokens": 16},
                     {"model": "test", "max_completion_tokens": 8192}]


def test_usage_records_truncation_without_completion_text():
    response = _fake_response()
    response.choices[0].finish_reason = "length"
    assert llm._usage_record(response)["finish_reasons"] == ["length"]
