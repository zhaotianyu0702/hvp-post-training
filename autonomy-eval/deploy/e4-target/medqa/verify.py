#!/usr/bin/env python3
import json, math,pathlib,sys
folder,expected = pathlib.Path(sys.argv[1]),int(sys.argv[2]); expected_ids={str(i) for i in range(expected)}
source = [json.loads(x) for x in pathlib.Path(sys.argv[3]).read_text().splitlines() if x.strip()] if len(sys.argv)>3 else None
samples=list(folder.rglob('samples_*.jsonl'));results=list(folder.rglob('results_*.json'))
assert len(samples)==len(results)==1, 'Expected exactly one native samples and one results file'
rows=[json.loads(x) for x in samples[0].read_text().splitlines() if x.strip()]
assert len(rows)==expected and {str(r['doc_id']) for r in rows}==expected_ids
for r in rows:
 assert r['doc']['id']==f"test-{int(r['doc_id']):05}" and isinstance(r.get('acc'),(int,float)) and math.isfinite(r['acc'])
 if source is not None: assert r['doc']==source[int(r['doc_id'])]
 responses=r['resps']; assert len(responses)==4
 likelihoods=[float(choice[0][0]) for choice in responses]
 assert all(math.isfinite(x) for x in likelihoods)
 predicted=max(range(4),key=lambda i:likelihoods[i]); target=r['target']
 gold=ord(target)-ord('A') if isinstance(target,str) and target in 'ABCD' else int(target)
 assert r['acc']==int(predicted==gold) and r['acc_norm']==r['acc']
results_json=json.loads(results[0].read_text()); print(f'verified {len(rows)} native samples, ids, finite accuracy; results {results[0]}')
