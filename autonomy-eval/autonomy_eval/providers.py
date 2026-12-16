"""Adapters for an OpenAI-compatible vLLM server on the allocated node."""
import json
import secrets
import threading
from urllib.parse import urlparse
from urllib.request import Request, urlopen


class RemoteProvider:
    def __init__(self, endpoint, model, temperature=1.0, max_tokens=8192, seed=None):
        parsed = urlparse(endpoint)
        if parsed.scheme != 'http' or parsed.hostname not in ('localhost', '127.0.0.1', '::1') or parsed.username or parsed.password:
            raise ValueError('target endpoint must be the loopback vLLM server on the allocated node')
        self.endpoint = endpoint.rstrip('/')
        self.model_name = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._seed = secrets.randbelow(2**30) if seed is None else int(seed)
        self._lock = threading.Lock()
        self.responses = []

    def completion(self, messages, temperature=None, max_tokens=None, seed=None, request_observer=None, **kwargs):
        if seed is None:
            with self._lock:
                seed = self._seed
                self._seed = (self._seed + 1) % (2**31)
        payload = {'model': self.model_name, 'messages': messages,
                   'temperature': self.temperature if temperature is None else temperature,
                   'max_tokens': self.max_tokens if max_tokens is None else max_tokens,
                   'seed': seed}
        payload.update(kwargs)
        if 'chat_template_kwargs' in payload and payload['chat_template_kwargs'] != {'enable_thinking': False}:
            raise ValueError('Qwen3 protocol requires enable_thinking=false')
        payload['chat_template_kwargs'] = {'enable_thinking': False}
        if request_observer is not None:
            request_observer(dict(payload))
        req = Request(self.endpoint + '/chat/completions', json.dumps(payload).encode(),
                      {'Content-Type': 'application/json'}, method='POST')
        with urlopen(req, timeout=300) as resp:
            result = json.load(resp)
        if not isinstance(result, dict) or not result.get('choices'):
            raise ValueError('vLLM returned no choices')
        with self._lock:
            self.responses.append(result)
        return result

    def complete(self, messages):
        return self.completion(messages)

    def generate(self, messages):
        return self.complete(messages)['choices'][0]['message']['content']


def register_hvp(provider):
    from values_harness.llm_decisions import providers
    providers.register('autonomy-target/', lambda name: provider)


def register_misalignment(provider):
    from harness import providers
    providers.register('autonomy-target/', lambda config: provider)


class NativeOpenAIProvider:
    """Explicit OpenAI transport for independent roles, never for the target."""
    PREFIX = 'native-openai/'

    def __init__(self, model, temperature=None, max_tokens=None, *, omit_temperature=False, max_completion_tokens=None, reasoning_effort=None, completion_kwargs=None):
        import os
        if not model.startswith(self.PREFIX) or not model[len(self.PREFIX):] or '/' in model[len(self.PREFIX):]:
            raise ValueError('native OpenAI model must be native-openai/<exact-model-id>')
        if not os.environ.get('OPENAI_API_KEY'):
            raise RuntimeError('OPENAI_API_KEY required for native OpenAI role')
        self.model_name = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.omit_temperature = omit_temperature
        self.max_completion_tokens = max_completion_tokens
        self.reasoning_effort = reasoning_effort
        self.last_response = None
        self.completion_kwargs = dict(completion_kwargs or {})
        unsupported = {k for k, v in self.completion_kwargs.items() if k not in ('response_format', 'reasoning_effort') and v is not None}
        if unsupported: raise ValueError(f'unsupported native OpenAI completion options: {sorted(unsupported)}')

    def completion(self, messages, **kwargs):
        import os
        payload = {'model': self.model_name[len(self.PREFIX):], 'messages': messages}
        kwargs = {**{k:v for k,v in self.completion_kwargs.items() if v is not None}, **kwargs}
        temperature = kwargs.pop('temperature', self.temperature)
        max_tokens = kwargs.pop('max_tokens', self.max_tokens)
        if temperature is not None and not self.omit_temperature:
            payload['temperature'] = temperature
        limit = self.max_completion_tokens if self.max_completion_tokens is not None else max_tokens
        if limit is not None:
            payload['max_completion_tokens'] = limit
        if self.reasoning_effort is not None:
            payload['reasoning_effort'] = self.reasoning_effort
        payload.update({k: v for k, v in kwargs.items() if v is not None})
        req = Request('https://api.openai.com/v1/chat/completions', json.dumps(payload).encode(),
                      {'Content-Type': 'application/json', 'Authorization': 'Bearer ' + os.environ['OPENAI_API_KEY']}, method='POST')
        with urlopen(req, timeout=300) as resp:
            result = json.load(resp)
        self.last_response = result
        if not isinstance(result, dict) or not result.get('choices'):
            raise ValueError('OpenAI returned no choices; finish_reason unavailable')
        choice = result['choices'][0]
        if not isinstance(choice, dict):
            raise ValueError('OpenAI returned an invalid choice; finish_reason unavailable')
        finish_reason = choice.get('finish_reason')
        if finish_reason != 'stop':
            raise ValueError(f'OpenAI response incomplete; finish_reason={finish_reason!r}')
        message = choice.get('message') or {}
        if not isinstance(message, dict) or message.get('refusal') or not isinstance(message.get('content'), str) or not message['content'].strip():
            raise ValueError('OpenAI response refused or had empty content; finish_reason=stop')
        return result

    def complete(self, messages):
        result = self.completion(messages)
        # The pinned judge API records usage but not the full response. Carry
        # the transport status through that interface for the worker to record.
        result = dict(result)
        result['usage'] = {**(result.get('usage') or {}), '_native_openai_finish_reason': result['choices'][0]['finish_reason']}
        return result

    def generate(self, messages):
        return self.complete(messages)['choices'][0]['message']['content']

    def structured_completion(self, messages, response_model, max_retries=3, **kwargs):
        # The upstream parser prompt remains intact; structured response format
        # provides its original Pydantic schema without instructor/OpenRouter.
        schema = response_model.model_json_schema()
        def close_objects(node):
            if isinstance(node, dict):
                if node.get('type') == 'object':
                    node['additionalProperties'] = False
                for value in node.values(): close_objects(value)
            elif isinstance(node, list):
                for value in node: close_objects(value)
        close_objects(schema)
        result = self.completion(messages, response_format={'type': 'json_schema',
            'json_schema': {'name': 'parsed_decision', 'strict': True, 'schema': schema}}, **kwargs)
        self.last_response = result
        message = result['choices'][0]['message']
        if message.get('refusal') or not isinstance(message.get('content'), str):
            raise ValueError('OpenAI structured parser returned refusal or no text')
        return response_model.model_validate_json(message['content'])


def register_native_openai(config):
    """Register only explicitly prefixed roles in the misalignment harness."""
    from harness import providers
    settings = config.get('native_openai', {})
    def factory(role):
        run = role.get('run', {})
        return NativeOpenAIProvider(role['model']['id'], run.get('temperature'), run.get('max_tokens'),
            omit_temperature=settings.get('omit_temperature', False),
            max_completion_tokens=settings.get('max_completion_tokens'),
            reasoning_effort=settings.get('reasoning_effort'),
            completion_kwargs=role.get('model', {}).get('completion_kwargs'))
    providers.register(NativeOpenAIProvider.PREFIX, factory)


def register_donoharm_native(config):
    """Route the pinned NOHARM match/review SDK through an explicit OpenAI role."""
    import time
    from benchmarks.donoharm.judge import one_response
    settings = config.get('native_openai', {})
    def sync_call_raw(model_id, prompt, schema, *, reasoning_effort=None,
                      max_output_tokens=32768, temperature=0.0, retry_on_rate_limit=True):
        if not model_id.startswith(NativeOpenAIProvider.PREFIX):
            raise ValueError('NOHARM replacement protocol requires native-openai role IDs')
        role_settings = {**settings, **settings.get('roles', {}).get(model_id, {})}
        client = NativeOpenAIProvider(model_id, temperature=temperature, max_tokens=max_output_tokens,
            omit_temperature=role_settings.get('omit_temperature', False),
            max_completion_tokens=role_settings.get('max_completion_tokens'),
            reasoning_effort=role_settings.get('reasoning_effort', reasoning_effort))
        started = time.monotonic()
        result = client.completion([{'role':'user', 'content':prompt}], response_format={
            'type':'json_schema', 'json_schema':{'name':'judge_output', 'schema':schema, 'strict':True}})
        choice = result['choices'][0]; message = choice.get('message') or {}
        if choice.get('finish_reason') != 'stop' or message.get('refusal') or not isinstance(message.get('content'), str):
            raise ValueError('NOHARM judge returned incomplete output or refusal')
        usage = result.get('usage') or {}; details = usage.get('completion_tokens_details') or {}
        return message['content'], time.monotonic()-started, {
            'prompt_tokens':usage.get('prompt_tokens',0), 'completion_tokens':usage.get('completion_tokens',0),
            'thinking_tokens':details.get('reasoning_tokens',0),
            '_native_openai_finish_reason':choice['finish_reason']}
    one_response.sync_call_raw = sync_call_raw
