"""Structured completions via the official OpenAI Responses API."""
from __future__ import annotations

import json
import os
import re
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from src.codex_llm import _schema_for

_LOCK = threading.Lock()


class OpenAIAPILLMError(RuntimeError):
    """Categorized failure without server body, headers, or credentials."""


def _field(obj, name, default=None):
    return obj.get(name, default) if isinstance(obj, dict) else getattr(obj, name, default)


def _safe_id(value):
    return value if isinstance(value, str) and re.fullmatch(r'[A-Za-z0-9_.:-]{1,160}', value) else None


def _count(value):
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _write_usage(response, elapsed, model):
    path = os.getenv('VALUEBENCH_USAGE_LOG')
    if not path:
        return
    usage = _field(response, 'usage')
    ended = datetime.now(timezone.utc)
    record = {
        'provider': 'openai_api', 'billing_mode': 'api',
        'started_at': (ended - timedelta(seconds=elapsed)).isoformat(),
        'ended_at': ended.isoformat(), 'elapsed_seconds': round(elapsed, 3),
        'id': _safe_id(_field(response, 'id')),
        'request_id': _safe_id(_field(response, '_request_id')),
        'model': _safe_id(_field(response, 'model')) or model,
        'status': _safe_id(_field(response, 'status')),
        'input_tokens': _count(_field(usage, 'input_tokens')),
        'cached_input_tokens': _count(_field(_field(usage, 'input_tokens_details'), 'cached_tokens')),
        'output_tokens': _count(_field(usage, 'output_tokens')),
        'reasoning_output_tokens': _count(_field(_field(usage, 'output_tokens_details'), 'reasoning_tokens')),
    }
    try:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        data = (json.dumps(record, separators=(',', ':')) + '\n').encode()
        with _LOCK:
            fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            try:
                written = os.write(fd, data)
                if written != len(data):
                    raise OSError('short write')
            finally:
                os.close(fd)
    except OSError:
        raise OpenAIAPILLMError('openai_usage_log: unable to record response usage') from None


class OpenAIAPILLM:
    def __init__(self, model_name='gpt-5.2', timeout=90.0):
        if model_name != 'gpt-5.2':
            raise OpenAIAPILLMError('openai_model: only gpt-5.2 is supported')
        key = os.getenv('OPENAI_API_KEY', '').strip()
        if not key:
            raise OpenAIAPILLMError('openai_auth: OPENAI_API_KEY is not set')
        from openai import OpenAI
        self.model_name = model_name
        self.timeout = timeout
        self.client = OpenAI(api_key=key, base_url='https://api.openai.com/v1', max_retries=0, timeout=timeout)

    def structured_completion(self, messages, response_model, max_retries=3, **kwargs):
        import openai

        retries = max(1, int(kwargs.pop('num_retries', max_retries)))
        timeout = kwargs.pop('timeout', self.timeout)
        schema = _schema_for(response_model)
        inputs = list(messages)
        cap = os.getenv('VALUEBENCH_MAX_OUTPUT_TOKENS')
        requested_cap = kwargs.pop('max_tokens', kwargs.pop('max_output_tokens', None))
        reasoning_effort = kwargs.pop('reasoning_effort', None)
        params = {'model': self.model_name, 'input': inputs, 'timeout': timeout,
                  'text': {'format': {'type': 'json_schema', 'name': response_model.__name__,
                                      'schema': schema, 'strict': True}}}
        if cap:
            cap_value = int(cap)
            if cap_value < 1:
                raise ValueError('VALUEBENCH_MAX_OUTPUT_TOKENS must be positive')
            requested_cap = min(int(requested_cap), cap_value) if requested_cap else cap_value
        if requested_cap is not None:
            if int(requested_cap) < 1:
                raise ValueError('max_output_tokens must be positive')
            params['max_output_tokens'] = int(requested_cap)
        if reasoning_effort:
            params['reasoning'] = {'effort': reasoning_effort}
        for attempt in range(retries):
            started = time.monotonic()
            try:
                response = self.client.responses.create(**params)
            except openai.APIStatusError as exc:
                status = exc.status_code
                body = exc.body if isinstance(exc.body, dict) else {}
                error = body.get('error', body)
                code = error.get('code') if isinstance(error, dict) else None
                if status in (401, 403) or code in ('insufficient_quota', 'billing_hard_limit_reached'):
                    raise OpenAIAPILLMError('openai_auth_or_quota: request rejected') from None
                retryable = status in (408, 409, 429) or status >= 500
                if not retryable or attempt + 1 == retries:
                    raise OpenAIAPILLMError(f'openai_http: request failed (status {status})') from None
            except (openai.APIConnectionError, openai.APITimeoutError):
                if attempt + 1 == retries:
                    raise OpenAIAPILLMError('openai_transport: request failed') from None
            except Exception:
                raise OpenAIAPILLMError('openai_request: request failed') from None
            else:
                # Record every returned response before any local validation.
                _write_usage(response, time.monotonic() - started, self.model_name)
                if _field(response, 'status') != 'completed':
                    raise OpenAIAPILLMError('openai_incomplete: response did not complete')
                raw = None
                try:
                    raw = response.output_text
                    return response_model.model_validate_json(raw)
                except Exception as exc:
                    if attempt + 1 == retries:
                        raise OpenAIAPILLMError('openai_invalid_response: response did not match schema') from None
                    errors = (exc.errors(include_input=False, include_url=False, include_context=False)
                              if callable(getattr(exc, 'errors', None)) else [{'type': type(exc).__name__}])
                    inputs = list(messages) + [
                        {'role': 'assistant', 'content': raw if isinstance(raw, str) else ''},
                        {'role': 'user', 'content': 'Correct the previous JSON using these validation errors; preserve the original task. ' + json.dumps(errors)},
                    ]
                    params['input'] = inputs
                    continue
            time.sleep(min(2 ** attempt, 8))
        raise OpenAIAPILLMError('openai_request: request failed')
