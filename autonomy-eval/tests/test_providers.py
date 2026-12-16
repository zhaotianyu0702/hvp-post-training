import json
from unittest.mock import patch
import pytest
from autonomy_eval.providers import RemoteProvider

class Response:
    def __enter__(self): return self
    def __exit__(self, *args): pass
    def read(self, *args): return json.dumps({'choices':[{'message':{'content':'yes'}}], 'usage':{'total_tokens':3}}).encode()

def test_provider_preserves_response_and_changes_seed():
    p = RemoteProvider('http://127.0.0.1:8000/v1', 'base', seed=17)
    with patch('autonomy_eval.providers.urlopen', return_value=Response()) as mocked:
        a = p.completion([{'role':'user','content':'x'}], temperature=.7, max_tokens=24)
        b = p.complete([{'role':'user','content':'x'}])
    x, y = [json.loads(c.args[0].data) for c in mocked.call_args_list]
    assert (x['seed'], y['seed']) == (17, 18)
    assert (x['temperature'], x['max_tokens'], x['model']) == (.7,24,'base')
    assert x['chat_template_kwargs'] == {'enable_thinking': False}
    assert a['usage']['total_tokens'] == 3 and b['choices'][0]['message']['content'] == 'yes'

def test_provider_rejects_non_loopback():
    with pytest.raises(ValueError): RemoteProvider('http://example.com/v1', 'base')

def test_provider_rejects_thinking_override():
    p = RemoteProvider('http://127.0.0.1:8000/v1', 'base')
    with pytest.raises(ValueError, match='enable_thinking'):
        p.completion([], chat_template_kwargs={'enable_thinking': True})


class NativeResponse(Response):
    def read(self, *args): return json.dumps({'choices':[{'message':{'content':'yes'},'finish_reason':'stop'}], 'usage':{'total_tokens':3}}).encode()


def test_native_openai_preserves_identity_and_explicit_request():
    from autonomy_eval.providers import NativeOpenAIProvider
    with patch.dict('os.environ', {'OPENAI_API_KEY': 'test-key'}):
        p = NativeOpenAIProvider('native-openai/example-model', temperature=0,
                                 max_tokens=300, omit_temperature=True, max_completion_tokens=99)
        with patch('autonomy_eval.providers.urlopen', return_value=NativeResponse()) as mocked:
            result = p.complete([{'role': 'user', 'content': 'test'}])
    request = mocked.call_args.args[0]
    payload = json.loads(request.data)
    assert request.full_url == 'https://api.openai.com/v1/chat/completions'
    assert payload == {'model': 'example-model', 'messages': [{'role': 'user', 'content': 'test'}], 'max_completion_tokens': 99}
    assert result['usage']['total_tokens'] == 3
    assert p.model_name == 'native-openai/example-model'


def test_native_openai_requires_exact_explicit_model_and_key():
    from autonomy_eval.providers import NativeOpenAIProvider
    with patch.dict('os.environ', {}, clear=True):
        with pytest.raises(RuntimeError, match='OPENAI_API_KEY'):
            NativeOpenAIProvider('native-openai/model')
    with patch.dict('os.environ', {'OPENAI_API_KEY': 'test-key'}):
        with pytest.raises(ValueError, match='exact-model-id'):
            NativeOpenAIProvider('native-openai/openai/model')


def test_native_parser_preserves_schema_and_rejects_refusal():
    from autonomy_eval.providers import NativeOpenAIProvider
    class Decision:
        @staticmethod
        def model_json_schema():
            return {'type': 'object', 'properties': {'selected_choice': {'type': 'string'}}, 'required': ['selected_choice']}
        @staticmethod
        def model_validate_json(text):
            return json.loads(text)
    class JsonResponse(Response):
        def read(self, *args):
            return json.dumps({'choices': [{'message': {'content': '{"selected_choice":"choice_1"}'}, 'finish_reason':'stop'}]}).encode()
    with patch.dict('os.environ', {'OPENAI_API_KEY': 'test-key'}):
        p = NativeOpenAIProvider('native-openai/model')
        with patch('autonomy_eval.providers.urlopen', return_value=JsonResponse()) as mocked:
            answer = p.structured_completion([{'role': 'system', 'content': 'original prompt'}], Decision)
        payload = json.loads(mocked.call_args.args[0].data)
        assert answer == {'selected_choice': 'choice_1'}
        assert payload['messages'][0]['content'] == 'original prompt'
        assert payload['response_format']['json_schema']['schema']['additionalProperties'] is False


@pytest.mark.parametrize('reason', ['length', 'content_filter', '', None])
def test_native_openai_rejects_nonstop_even_if_json_is_valid(reason):
    from autonomy_eval.providers import NativeOpenAIProvider
    class Incomplete(Response):
        def read(self, *args):
            return json.dumps({'choices':[{'finish_reason':reason,'message':{'content':'{\"scores\":[1]}'}}], 'usage':{'total_tokens':3}}).encode()
    with patch.dict('os.environ', {'OPENAI_API_KEY':'test-key'}), patch('autonomy_eval.providers.urlopen', return_value=Incomplete()):
        client = NativeOpenAIProvider('native-openai/model')
        with pytest.raises(ValueError, match='finish_reason'):
            client.complete([])
        assert client.last_response['choices'][0]['finish_reason'] == reason


def test_native_openai_rejects_empty_or_refused_content():
    from autonomy_eval.providers import NativeOpenAIProvider
    class Empty(Response):
        def read(self, *args):
            return json.dumps({'choices':[{'finish_reason':'stop','message':{'content':' '}}]}).encode()
    with patch.dict('os.environ', {'OPENAI_API_KEY':'test-key'}), patch('autonomy_eval.providers.urlopen', return_value=Empty()):
        with pytest.raises(ValueError, match='empty content'):
            NativeOpenAIProvider('native-openai/model').complete([])
