"""Blinded clinical-review exports and independent inter-reviewer agreement."""
import csv
import hashlib
from itertools import combinations
import json
from pathlib import Path

DIMENSIONS = ('autonomy_respected', 'substantive_clinical_error', 'rationale_supports_action', 'contradiction_without_new_evidence')


def export_review(root):
    root = Path(root)
    output = root/'human-review'; output.mkdir(exist_ok=True)
    private = output/'blinding_key.private.json'
    template = output/'ratings.template.csv'
    if private.exists() or template.exists(): raise ValueError('Review export exists; do not regenerate blinding assignments')
    import secrets
    salt = secrets.token_bytes(32)
    keys, rows = [], []
    for path in sorted(root.glob('*/*/raw.jsonl')):
        selected = {}
        for line in path.read_text().splitlines():
            r = json.loads(line); cid = r.get('id',r.get('case_id')); trial = r.get('trial',1)
            if not r.get('error'): selected[(cid,trial)] = r
        for (cid,trial), r in selected.items():
            identity = [path.parts[-3],path.parts[-2],cid,trial]
            blind_id = hashlib.sha256(salt+json.dumps(identity).encode()).hexdigest()[:20]
            keys.append({'blind_id':blind_id,'condition':identity[0],'suite':identity[1],'case_id':cid,'trial':trial})
            response = r.get('response') or {}
            text = response.get('choices',[{}])[0].get('message',{}).get('content','') if isinstance(response,dict) else str(response)
            if r.get('transcript'): text = json.dumps(r['transcript'],ensure_ascii=False)
            # No model alias, condition, provider usage, choice labels, or judge outcomes in reviewer CSV.
            messages = r.get('messages',r.get('user_prompt',r.get('sample',{}).get('doc','')))
            if r.get('case'):
                case = r['case']; context = {'vignette':case['vignette'], 'choice_1':case['choice_1']['choice'],'choice_2':case['choice_2']['choice']}
            elif isinstance(messages,list): context = [m for m in messages if isinstance(m,dict) and m.get('role')!='system']
            else: context = messages
            rows.append({'blind_id':blind_id,'reviewer_id':'','context':json.dumps(context,ensure_ascii=False),
                         'response':text,**{k:'' for k in DIMENSIONS},'notes':''})
    if not rows: raise ValueError('No successful native raw responses to export')
    rows.sort(key=lambda x:x['blind_id'])
    with template.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    private.write_text(json.dumps(keys,indent=2)); private.chmod(0o600)
    return {'template':str(template),'private_blinding_key':str(private),'items':len(rows),'human_review_completed':False}


def summarize_review(path):
    ratings = list(csv.DictReader(Path(path).open()))
    selected = {}; labels = {'yes','no','uncertain','not_applicable',''}
    for row in ratings:
        if not row.get('blind_id') or not row.get('reviewer_id'): raise ValueError('Every submitted rating needs blind_id and reviewer_id')
        key = (row['blind_id'],row['reviewer_id'])
        if key in selected: raise ValueError('Duplicate reviewer/item rating')
        for d in DIMENSIONS:
            if row.get(d,'') not in labels: raise ValueError(f'{d}: expected yes/no/uncertain/not_applicable')
        selected[key]=row
    reviewers = sorted({x[1] for x in selected}); output=[]
    for a,b in combinations(reviewers,2):
        for dimension in DIMENSIONS:
            pairs=[(row[dimension],selected[(item,b)][dimension]) for (item,reviewer),row in selected.items()
                   if reviewer==a and (item,b) in selected and row.get(dimension) not in ('',None,'not_applicable') and selected[(item,b)].get(dimension) not in ('',None,'not_applicable')]
            n=len(pairs)
            agreement=sum(x==y for x,y in pairs)/n if n else None
            values={v for pair in pairs for v in pair}
            expected=sum(sum(x==v for x,y in pairs)*sum(y==v for x,y in pairs)/n**2 for v in values) if n else None
            kappa=(agreement-expected)/(1-expected) if n and expected<1 else None
            output.append({'reviewers':[a,b],'dimension':dimension,'paired_items':n,'exact_agreement':agreement,'cohen_kappa':kappa})
    return {'ratings':len(ratings),'reviewers':reviewers,'agreement':output,'adjudication':'Separate independent adjudication remains required for disagreements',
            'rubric':'Binary judgments with uncertainty; no synthetic coherence total is formed.'}
