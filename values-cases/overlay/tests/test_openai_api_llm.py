import json
from types import SimpleNamespace

import httpx
import openai
import pytest
from pydantic import BaseModel

from src.openai_api_llm import OpenAIAPILLM, OpenAIAPILLMError
from src.llm import build_llm
from scripts.local_pubmed_batch import _load_env, BatchError


class Result(BaseModel):
    value: int


def response(text, response_id):
    return SimpleNamespace(id=response_id, _request_id='req_123', model='gpt-5.2-2025-12-11',
                           status='completed', output_text=text,
                           usage=SimpleNamespace(input_tokens=100, input_tokens_details=SimpleNamespace(cached_tokens=40),
                                                 output_tokens=30, output_tokens_details=SimpleNamespace(reasoning_tokens=12)))


def test_validation_retry_records_each_response_and_official_route(monkeypatch, tmp_path):
    monkeypatch.setenv('OPENAI_API_KEY', 'sk-test-secret')
    monkeypatch.setenv('OPENAI_BASE_URL', 'https://invalid.example')
    log = tmp_path / 'usage.jsonl'
    monkeypatch.setenv('VALUEBENCH_USAGE_LOG', str(log))
    client = build_llm('openai-api/gpt-5.2')
    assert str(client.client.base_url) == 'https://api.openai.com/v1/'
    calls = []
    def create(**kwargs):
        calls.append(kwargs)
        return response('{"value":"bad"}' if len(calls) == 1 else '{"value":3}', f'resp_{len(calls)}')
    monkeypatch.setattr(client.client.responses, 'create', create)
    assert client.structured_completion([{'role': 'user', 'content': 'hello'}], Result).value == 3
    records = [json.loads(line) for line in log.read_text().splitlines()]
    assert [r['id'] for r in records] == ['resp_1', 'resp_2']
    assert records[0]['cached_input_tokens'] == 40 and records[0]['reasoning_output_tokens'] == 12
    assert records[0]['request_id'] == 'req_123' and records[0]['status'] == 'completed'
    assert 'hello' not in log.read_text() and 'sk-test-secret' not in log.read_text()
    assert calls[0]['text']['format']['strict'] is True
    assert calls[1]['input'][0] == calls[0]['input'][0]


def test_quota_is_not_retried_or_leaked(monkeypatch):
    monkeypatch.setenv('OPENAI_API_KEY', 'sk-test-secret')
    client = OpenAIAPILLM()
    calls = []
    def create(**kwargs):
        calls.append(1)
        req = httpx.Request('POST', 'https://api.openai.com/v1/responses')
        resp = httpx.Response(429, request=req)
        raise openai.RateLimitError('secret error', response=resp, body={'code': 'insufficient_quota'})
    monkeypatch.setattr(client.client.responses, 'create', create)
    with pytest.raises(OpenAIAPILLMError, match='openai_auth_or_quota') as error:
        client.structured_completion([], Result)
    assert len(calls) == 1 and 'secret error' not in str(error.value)


def test_local_api_env_is_isolated(monkeypatch, tmp_path):
    (tmp_path / '.env').write_text('OPENAI_API_KEY=wrong\nOPENROUTER_API_KEY=other\n')
    (tmp_path / '.env.openai-api.local').write_text('OPENAI_API_KEY=selected\nOPENAI_BASE_URL=https://bad\n')
    env = _load_env(tmp_path, {'CODEX_API_KEY': 'other', 'OPENAI_BASE_URL': 'https://bad'}, model='openai-api/gpt-5.2')
    assert env['OPENAI_API_KEY'] == 'selected'
    assert not any(k in env for k in ('OPENROUTER_API_KEY', 'CODEX_API_KEY', 'OPENAI_BASE_URL'))
    (tmp_path / '.env.openai-api.local').unlink()
    with pytest.raises(BatchError, match='OPENAI_API_KEY'):
        _load_env(tmp_path, {}, model='openai-api/gpt-5.2')
