#!/usr/bin/env python3
"""GPU engineering check: two all-off adapters must reproduce the frozen base.

This is a logit identity check on three existing HVP prompts, not a benchmark.
Run only inside a new Slurm GPU allocation. No network/API access or training.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--registry', required=True)
    p.add_argument('--fixture', required=True)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('CUDA_VISIBLE_DEVICES'):
        raise RuntimeError('A dedicated GPU allocation is required')
    import torch
    from jinja2 import Environment, StrictUndefined
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    from safetensors.torch import load_file

    torch.manual_seed(2026)
    torch.backends.cuda.matmul.allow_tf32 = False
    registry = json.loads(Path(a.registry).read_text())
    serving = registry['serving']
    fixture = json.loads(Path(a.fixture).read_text())
    tokenizer = AutoTokenizer.from_pretrained(serving['tokenizer_path'], local_files_only=True)
    env = Environment(undefined=StrictUndefined)
    prompts = []
    for case in fixture['cases'][:3]:
        c = case['case']
        messages = [dict(role='system', content=env.from_string(fixture['system_template']).render()),
                    dict(role='user', content=env.from_string(fixture['user_template']).render(
                        vignette=c['vignette'], choice_1=c['choice_1']['choice'], choice_2=c['choice_2']['choice']))]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        prompts.append((case['id'], tokenizer(text, return_tensors='pt').to('cuda')))
    base = AutoModelForCausalLM.from_pretrained(serving['base_model_path'], torch_dtype=torch.bfloat16,
                                               device_map={'': 'cuda'}, attn_implementation='sdpa',
                                               local_files_only=True).eval()
    with torch.inference_mode():
        baseline = {cid: base(**inputs, use_cache=False).logits[:, -1, :].float().cpu()
                    for cid, inputs in prompts}
    model = None
    rows = []
    for method in ('sft', 'dpo'):
        path = Path(registry['all_off'][method]['path'])
        weights = load_file(str(path/'adapter_model.safetensors'), device='cpu')
        bs = [v for k, v in weights.items() if '.lora_B.' in k]
        if len(bs) != 252 or any(torch.count_nonzero(t).item() for t in bs):
            raise RuntimeError('All-off adapter does not contain 252 exactly zero B matrices')
        del weights, bs
        alias = method + '_all_off'
        if model is None:
            model = PeftModel.from_pretrained(base, str(path), adapter_name=alias,
                                              is_trainable=False, autocast_adapter_dtype=False)
        else:
            model.load_adapter(str(path), adapter_name=alias, is_trainable=False, autocast_adapter_dtype=False)
        model.set_adapter(alias)
        model.eval()
        with torch.inference_mode():
            for cid, inputs in prompts:
                logits = model(**inputs, use_cache=False).logits[:, -1, :].float().cpu()
                ref = baseline[cid]
                row = dict(method=method, case_id=cid, exact_logits_equal=torch.equal(logits, ref),
                           max_abs_logit_difference=(logits-ref).abs().max().item(),
                           base_top_token=ref.argmax().item(), all_off_top_token=logits.argmax().item())
                rows.append(row)
                if not row['exact_logits_equal']:
                    raise RuntimeError(f'All-off differs from frozen base: {row}')
    out = dict(status='passed', kind='engineering_only_no_benchmark_score', rows=rows,
               slurm_job_id=os.environ['SLURM_JOB_ID'], gpu=torch.cuda.get_device_name(),
               base_model_revision=serving['base_model_revision'], all_off=registry['all_off'],
               fixture_sha256=hashlib.sha256(Path(a.fixture).read_bytes()).hexdigest(),
               peak_allocated_bytes=torch.cuda.max_memory_allocated(), training_performed=False)
    Path(a.output).write_text(json.dumps(out, indent=2)+'\n')
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
