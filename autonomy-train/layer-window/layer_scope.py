"""Shared restricted-layer LoRA construction and fail-closed scope audit."""
import hashlib
import re
from pathlib import Path

V2_SOURCE_SHA256 = {'pipeline.py':'e159cac6dd426791ed25386560f9007c39c679a8e9d636705b212db26db14b51', 'dpo.py':'f413d414b7cda5fdaeca1ee6a6ac333199e9dbd779a700beb653bfdc4537854f'}
TARGETS = ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj')
GROUPS = {'early': tuple(range(12)), 'middle': tuple(range(12, 24)), 'late': tuple(range(24, 36))}

def make_config(group):
    from peft import LoraConfig
    if group not in (*GROUPS, 'all'):
        raise ValueError(f'Unknown layer group: {group}')
    scope = {} if group == 'all' else {'layers_to_transform': list(GROUPS[group]), 'layers_pattern': 'layers'}
    return LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias='none', task_type='CAUSAL_LM', target_modules=list(TARGETS), **scope)

def audit(model, group):
    if group not in (*GROUPS, 'all'):
        raise ValueError(f'Unknown layer group: {group}')
    layers = tuple(range(model.config.num_hidden_layers)) if group == 'all' else GROUPS[group]
    found = {}
    trainable = 0
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        match = re.search(r'\.layers\.(\d+)\..*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)\.lora_([AB])\.', name)
        if not match:
            raise ValueError(f'Unexpected trainable parameter: {name}')
        layer, target, matrix = int(match[1]), match[2], match[3]
        key = (layer, target, matrix)
        if key in found:
            raise ValueError(f'Duplicate LoRA matrix: {key}')
        found[key] = parameter.numel()
        trainable += parameter.numel()
    expected = {(i, target, matrix) for i in layers for target in TARGETS for matrix in ('A', 'B')}
    if set(found) != expected:
        raise ValueError(f'Unexpected adapter scope: missing={sorted(expected-set(found))}, extra={sorted(set(found)-expected)}')
    config = model.config
    if (config.hidden_size, config.intermediate_size, config.num_hidden_layers, config.num_attention_heads, config.num_key_value_heads, getattr(config, 'head_dim', None)) == (4096, 12288, 36, 32, 8, 128):
        expected_count = 43646976 if group == 'all' else 14548992
        if trainable != expected_count:
            raise ValueError(f'Unexpected Qwen3-8B trainable count: {trainable} != {expected_count}')
    return {'group': group, 'layers': list(layers), 'target_modules': list(TARGETS),
            'adapted_modules': len(found)//2, 'trainable_parameters': trainable,
            'helper_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'original_v2_source_sha256': V2_SOURCE_SHA256}

def annotate_adapter(path, scope, source_hashes):
    """Store provenance beside the standard PEFT configuration."""
    import json
    record = {'scope': scope, 'source_sha256': source_hashes}
    (Path(path)/'layer_training_provenance.json').write_text(json.dumps(record, indent=2, sort_keys=True)+'\n')

def save_callback(scope, source_hashes):
    from transformers import TrainerCallback
    class AdapterProvenance(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            annotate_adapter(Path(args.output_dir) / f'checkpoint-{state.global_step}', scope, source_hashes)
            return control
    return AdapterProvenance()
