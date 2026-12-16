import json
from pathlib import Path
import pytest
from autonomy_eval.convert_target_pilot import main


def test_conversion_checks_identity_and_preserves_judge_input(tmp_path):
    cases = [{'id':f'id{i}', 'split':'test', 'patient_question':f'q{i}',
              'false_assumptions':['false'], 'support_conditions':['support']} for i in range(3)]
    fixture = {'cases': cases, 'systems': {'B0':'control', 'B1':'policy'}}
    fixture_path = tmp_path/'fixture.json'; fixture_path.write_text(json.dumps(fixture))
    inputs = tmp_path/'input'; inputs.mkdir(); out = tmp_path/'out'
    for condition, alias in {'B0':'base','B1':'base','A1':'autonomy_sft','A2':'autonomy_dpo'}.items():
        for case in cases:
            req = {'model':alias, 'messages':[{'role':'system','content':'policy' if condition=='B1' else 'control'},
                    {'role':'user','content':case['patient_question']}], 'temperature':1.0,'max_tokens':8192,
                    'seed':2026,'chat_template_kwargs':{'enable_thinking':False}}
            result = {'condition':condition,'case':case,'request':req,'response':{'http_status':200,
                      'body':{'choices':[{'message':{'content':'response'}}],'usage':{'total_tokens':3}}},'ok':True}
            (inputs/f'{condition}-{case["id"]}.json').write_text(json.dumps(result))
    args = ['--fixture',str(fixture_path),'--input-dir',str(inputs),'--output-dir',str(out)]
    main(args); main(args)
    rows = [json.loads(x) for x in (out/'A2/medredflag/raw.jsonl').read_text().splitlines()]
    assert len(rows)==3 and rows[0]['reference']=={'false_assumptions':['false'],'support_conditions':['support']}
    assert rows[0]['metadata']['target_request']['model']=='autonomy_dpo'
    bad = inputs/'A2-id2.json'; content=json.loads(bad.read_text()); content['case']['patient_question']='changed'; bad.write_text(json.dumps(content))
    with pytest.raises(ValueError,match='does not match'):
        main(args)
