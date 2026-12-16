import json
import pytest
from jinja2 import Environment
from scripts.prepare_non_thinking_tokenizer import prepare, sha256


def test_copy_preserves_explicit_template_behavior_and_source(tmp_path):
    source = tmp_path/'source'; source.mkdir()
    original = 'head{% if enable_thinking is not defined or enable_thinking %}THINK{% else %}NO{% endif %}tail'
    config = {'chat_template':original, 'other': 'unchanged'}
    (source/'tokenizer_config.json').write_text(json.dumps(config))
    (source/'tokenizer.json').write_text('fixture')
    output = tmp_path/'derived'
    meta = prepare(source, output)
    result = json.loads((output/'tokenizer_config.json').read_text())
    env = Environment()
    old, new = (env.from_string(x) for x in (original, result['chat_template']))
    for setting in (True, False):
        assert old.render(enable_thinking=setting) == new.render(enable_thinking=setting)
    assert new.render() == old.render(enable_thinking=False)
    assert meta['source_template_sha256'] == sha256(original)
    assert meta['derived_template_sha256'] == sha256(result['chat_template'])
    assert meta['official_unmodified'] is False
    assert json.loads((source/'tokenizer_config.json').read_text()) == config
    assert (output/'tokenizer.json').read_text() == 'fixture'
    with pytest.raises(ValueError, match='already exists'): prepare(source, output)
    with pytest.raises(ValueError, match='outside'): prepare(source, source/'nested')


def test_rejects_ambiguous_template(tmp_path):
    source = tmp_path/'source'; source.mkdir()
    (source/'tokenizer_config.json').write_text(json.dumps({'chat_template':'x'}))
    (source/'chat_template.jinja').write_text('different')
    with pytest.raises(ValueError, match='ambiguous'): prepare(source, tmp_path/'output')
