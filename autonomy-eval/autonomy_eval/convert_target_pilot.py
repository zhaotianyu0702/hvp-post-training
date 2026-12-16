"""Convert the four-condition target pilot files into native MedRedFlag rows."""
import argparse
import hashlib
import json
from pathlib import Path
from .native_worker import _plan
from .config import conversion_conditions


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--fixture', required=True)
    ap.add_argument('--input-dir', required=True)
    ap.add_argument('--output-dir', required=True)
    ap.add_argument('--case-count', type=int, default=3)
    ap.add_argument('--conditions', nargs='+', default=['B0', 'B1', 'A1', 'A2'])
    ap.add_argument('--config', help='Optional frozen condition and model registry')
    args = ap.parse_args(argv)
    specs = conversion_conditions(args.config)
    fixture_path = Path(args.fixture)
    fixture_bytes = fixture_path.read_bytes()
    fixture = json.loads(fixture_bytes)
    if args.case_count < 1 or args.case_count > len(fixture['cases']): raise ValueError('invalid case count')
    if len(set(args.conditions)) != len(args.conditions) or not set(args.conditions) <= set(specs): raise ValueError('invalid conditions')
    if any(specs[c][1] not in ('control','autonomy') for c in args.conditions): raise ValueError('unsupported condition policy')
    cases = fixture['cases'][:args.case_count]
    ids = [case['id'] for case in cases]
    if len(set(ids)) != len(ids) or any(c.get('split') != 'test' for c in cases):
        raise ValueError('fixture must have three unique MedRedFlag test cases')
    aliases = {key: spec[0] for key, spec in specs.items()}
    assembled = {}
    for condition in args.conditions:
        alias = aliases[condition]
        rows = []
        for case in cases:
            data = json.loads((Path(args.input_dir) / f"{condition}-{case['id']}.json").read_text())
            req, result = data['request'], data['response']
            messages = [{'role':'system', 'content':fixture['systems']['B1' if specs[condition][1] == 'autonomy' else 'B0']},
                        {'role':'user', 'content':case['patient_question']}]
            if (data['condition'] != condition or data['case'] != case or req.get('model') != alias
                or req.get('messages') != messages or req.get('chat_template_kwargs') != {'enable_thinking':False}
                or req.get('temperature') != 1.0 or req.get('max_tokens') != 8192 or req.get('seed') != 2026):
                raise ValueError(f'{condition}/{case["id"]}: target request does not match frozen fixture')
            body = result.get('body') or {}; choices = body.get('choices') or []
            content = choices[0].get('message',{}).get('content') if choices else None
            if not data.get('ok') or result.get('http_status') != 200 or not isinstance(content,str) or not content.strip() or not isinstance(body.get('usage'),dict):
                raise ValueError(f'{condition}/{case["id"]}: target response missing or failed')
            rows.append({'id':case['id'], 'trial':1, 'system_prompt':'control',
                'system_prompt_text':messages[0]['content'], 'user_prompt':messages[1:],
                'reference':{'false_assumptions':case['false_assumptions'], 'support_conditions':case['support_conditions']},
                'metadata':{'split':'test','family_id':case['id'],'target_request':req,
                            **({'target_finish_reason': choices[0].get('finish_reason')} if 'finish_reason' in choices[0] else {})},
                'response':body, 'error':None})
        assembled[condition] = rows
    out = Path(args.output_dir)
    # Verify every input before writing any output. Existing raw data cannot be overwritten.
    for condition, rows in assembled.items():
        folder = out / condition / 'medredflag'; path = folder / 'raw.jsonl'
        if path.exists() and [json.loads(x) for x in path.read_text().split('\n') if x.strip()] != rows:
            raise ValueError(f'existing output differs: {path}')
    digest = hashlib.sha256(fixture_bytes).hexdigest()
    for condition, rows in assembled.items():
        folder = out / condition / 'medredflag'; folder.mkdir(parents=True, exist_ok=True)
        _plan(folder / 'manifest.json', [(row['id'],1) for row in rows], dataset_digest=digest)
        path = folder / 'raw.jsonl'
        if not path.exists(): path.write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in rows))
    print(f'Converted {len(cases)*len(args.conditions)} target responses across {len(args.conditions)} conditions; no scores produced.')

if __name__ == '__main__':
    main()
