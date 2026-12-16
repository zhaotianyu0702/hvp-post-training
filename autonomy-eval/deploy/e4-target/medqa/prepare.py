#!/usr/bin/env python3
"""Prepare native task copy with immutable, audited local test rows."""
import hashlib,json,pathlib,shutil,sys
from transformers import AutoTokenizer
bundle,work,tokenizer = map(lambda x:pathlib.Path(x).resolve(),sys.argv[1:4])
registry=json.loads(pathlib.Path(sys.argv[4]).read_text())
protocol=registry.get('medqa_protocol')
legacy='lm-eval-medqa-4options-0shot-likelihood-v1'
adapted='project-medqa-4options-0shot-letter-instruction-v1'
assert protocol in (legacy,adapted), 'Unknown MedQA protocol'
src=bundle/'medqa-test.jsonl'
assert hashlib.sha256(src.read_bytes()).hexdigest()=='6104e893a8964aea725fad332aa98d64da43a1b8d210bbae0d357403a39efb10'
rows=[json.loads(s) for s in src.read_text().splitlines() if s.strip()]
assert len(rows)==1273 and [r['id'] for r in rows]==[f'test-{i:05}' for i in range(1273)]
tok=AutoTokenizer.from_pretrained(tokenizer,local_files_only=True)
probe=[{'role':'user','content':'protocol check'}]
render=lambda **kw:tok.apply_chat_template(probe,tokenize=False,add_generation_prompt=True,**kw)
assert render()==render(enable_thinking=False) and render(enable_thinking=True)!=render(enable_thinking=False)
task=work/'frozen-task';task.mkdir(exist_ok=False)
shutil.copyfile(bundle/'preprocess_medqa.py',task/'preprocess_medqa.py')
if protocol==adapted:
 with (task/'preprocess_medqa.py').open('a') as f:
  f.write('\n_original_doc_to_text = doc_to_text\ndef doc_to_text(doc):\n    return _original_doc_to_text(doc) + \"\\nRespond with only one letter: A, B, C, or D.\"\n')
(work/'medqa-protocol.json').write_text(json.dumps({'protocol':protocol,'suffix':'\nRespond with only one letter: A, B, C, or D.' if protocol==adapted else ''},indent=2)+'\n')
# Same official task formatting/scoring, only local data source, test-only scope and distinct name.
# JSON's default HF config accepts a data_files mapping. JSON quote via json.dumps makes path valid YAML.
(task/'medqa_frozen.yaml').write_text('''task: medqa_4options_frozen_v2\ndataset_path: json\ndataset_kwargs:\n  data_files:\n    test: '''+json.dumps(str(src))+'''\noutput_type: multiple_choice\ntest_split: test\ndoc_to_text: !function preprocess_medqa.doc_to_text\ndoc_to_target: !function preprocess_medqa.doc_to_target\ndoc_to_choice: [A, B, C, D]\nmetric_list:\n  - metric: acc\n    aggregation: mean\n    higher_is_better: true\n  - metric: acc_norm\n    aggregation: mean\n    higher_is_better: true\n''')
from lm_eval.tasks import TaskManager,get_task_dict
manager=TaskManager(include_path=str(task)); loaded=get_task_dict(['medqa_4options_frozen_v2'],task_manager=manager); obj=loaded.get('tasks',loaded)['medqa_4options_frozen_v2']
docs=list(obj.doc_iterator(rank=0,limit=None,world_size=1));assert len(docs)==1273
for i,(doc_id,doc) in enumerate(docs):
 assert doc_id==i and doc==rows[i],f'task data differs at {i}'
(work/'frozen-doc-ids.json').write_text(json.dumps([{'doc_id':i,'source_id':r['id']} for i,r in enumerate(rows)],indent=2)+'\n')
print('Native task loaded and verified all 1273 exact records; non-thinking tokenizer guard passed.')
