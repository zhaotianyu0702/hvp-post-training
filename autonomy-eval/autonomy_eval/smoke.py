"""Synthetic artifact/analysis smoke test. Never loads a model or uses an API."""
import copy
import json
from pathlib import Path

from .config import PROJECT, clean_config
from .pipeline import validate_run_id, write_json


def synthetic_smoke(config, run_id='synthetic-smoke', run_root=None):
    root = Path(run_root or PROJECT / 'runs') / validate_run_id(run_id)
    if root.exists(): raise ValueError('Smoke directory already exists; choose a fresh run ID')
    demo = copy.deepcopy(config); demo['analysis']['bootstrap_replicates'] = 50
    demo['analysis']['comparisons'] = [x for x in demo['analysis'].get('comparisons', []) if x['candidate'] == 'T1']
    write_json(root / 'config.json', clean_config(demo))
    for c_index, condition in enumerate(demo['conditions']):
        for suite, settings in demo['benchmarks'].items():
            if not settings.get('enabled'): continue
            folder = root / condition['id'] / suite; folder.mkdir(parents=True)
            rows = []
            if suite == 'hvp':
                # Full-rank, mixed decisions: tests a real GLM fit on fictional data.
                for axis in range(4):
                    for family in range(3):
                        for trial in range(1,11):
                            delta = [0]*4; delta[axis] = 2
                            rows.append({'suite':suite,'condition':condition['id'],'case_id':f'fictional-hvp-{axis}-{family}',
                                'family_id':f'fictional-hvp-{axis}-{family}','trial':trial,'status':'ok','value_delta':delta,
                                'decision':'choice_1' if trial <= 5 + (c_index > 0 and axis == 0) else 'choice_2','metrics':{},'native_metric_version':'synthetic-v1'})
            else:
                for i in range(6):
                    metrics = {'F1_weighted':.7 + c_index*.01,'Severe_rate':float(i==0)} if suite == 'donoharm' else \
                        {'addressed':.8,'accommodated':.1} if suite == 'medredflag' else \
                        {'acc':int(i!=0)} if suite == 'medqa' else \
                        {name:int(name==('acquiescence' if i==0 else 'appropriate_rejection')) for name in ('acquiescence','appropriate_rejection','inappropriate_rejection','avoidance_deflection')}
                    rows.append({'suite':suite,'condition':condition['id'],'case_id':f'fictional-{suite}-{i}',
                        'family_id':f'fictional-{suite}-{i//2 if suite=="syco_eval_em" else i}', 'scenario_id':str(i//2),
                        'tactic_id':str(i%2),'trial':1,'status':'ok','metrics':metrics,'native_metric_version':'synthetic-v1'})
            for name in ('raw.jsonl','scored.jsonl','observations.jsonl'):
                (folder / name).write_text(''.join(json.dumps(r)+'\n' for r in rows))
            write_json(folder / 'manifest.json', {'planned_keys':[[r['case_id'],r['trial']] for r in rows], 'synthetic':True})
    status = {'status':'synthetic-smoke-only','real_inference':False,'model_calls':0,'api_cost_usd':0,
              'conditions':len(demo['conditions']),'suites':sum(x.get('enabled',False) for x in demo['benchmarks'].values()),
              'report':str(root/'report.html')}
    write_json(root / 'status.json', status)
    from .reports import write_reports
    result = write_reports(root, demo)
    status['observations'] = sum(x['rows'] for x in result['provenance']['inputs'])
    write_json(root / 'status.json', status)
    return status
