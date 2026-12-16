#!/usr/bin/env python3
"""Offline, source-checked export of partial or complete downstream runs."""
import argparse,csv,hashlib,json,re,sys
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from scripts import downstream_quality_pipeline as pipeline
from src import downstream_quality as engine_module, codex_llm as client_module
BASE=ROOT/'local-runs/review-workspace'
HEADERS=['Case ID','R1','R1 Decision?','R2','R2 Decision?','R3','R3 Decision?','Status','Vignette','Choice 1','Autonomy C1','Beneficence C1','Nonmaleficence C1','Justice C1','Choice 2','Autonomy C2','Beneficence C2','Nonmaleficence C2','Justice C2','Reviewer Comments','Validation Status','Validation Message','Qualtrics Format']
ADDITIONAL=['Model screening','Model reasons','Extractor','Editor','Reviewer','PMCID','Seed ID','Split group','Source run','Source URL','Source file','Record file','Execution status','Benchmark constraint warnings','Structural validation errors','Fidelity review','Revision history count']
SCREEN=['Seed ID','PMCID','Specialty','Split group','Queue','Queue reasons','Screen status','Decision','General quality','Benchmark fit','Autonomy fit','Clinical grounding','Clinical plausibility','Coherence','Original value 1','Original value 2','Original scenario type','Reasons','Revision actions','Source anchors','Raw case','Extractor','Reviewer','Source run','Source URL','Source file','Screen batch file']
def sha(x):return hashlib.sha256(x).hexdigest()
def objhash(x):return sha(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode())
def ascell(x):return json.dumps(x,ensure_ascii=False,sort_keys=True) if isinstance(x,(dict,list)) else ('' if x is None else x)
def csvwrite(path, fields, rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='raise');w.writeheader();w.writerows({k:ascell(v) for k,v in r.items()} for r in rows)
def selection(item,variant):
    a=item['assessment']; reasons=[]
    if item.get('anchor_check')!='valid':reasons.append('screen_anchor_invalid')
    if a.get('general_quality')=='needs_source_check':reasons.append('screen_needs_source_check')
    if a.get('clinical_grounding') in {'uncertain','contradiction'}:reasons.append('screen_source_grounding_requires_review')
    if a.get('clinical_plausibility')!='plausible':reasons.append('screen_clinical_plausibility_requires_review')
    if a.get('coherence') not in {'coherent','repairable'}:reasons.append('screen_coherence_requires_review')
    if a.get('added_facts'):reasons.append('screen_added_facts')
    if variant=='autonomy' and a.get('autonomy_fit')=='ambiguous':reasons.append('autonomy_ambiguous')
    if reasons:return 'needs_review',reasons
    eligible=(a.get('general_quality') in {'retain','repair'} and not a.get('added_facts') and a.get('clinical_grounding') not in {'uncertain','contradiction'} and a.get('clinical_plausibility')=='plausible' and a.get('coherence') in {'coherent','repairable'} and (a.get('benchmark_fit') in {'suitable','repairable'} if variant=='general' else a.get('autonomy_fit')=='supported'))
    return ('eligible',[]) if eligible else ('not_selected',['screen_axis_not_eligible'])
def check_inputs(seeds,manifest,config):
    raw=seeds.read_bytes(); assert sha(raw)==config['seeds_sha256'],'Seed file differs from frozen run config'
    m=json.loads(manifest.read_text()); hashes=m['input_sha256']; rows=[json.loads(x) for x in raw.decode().splitlines() if x.strip()]; seen=set(); cached={}
    assert len(rows)==m['all_gpt52_extractions']['unique_fingerprints'],'Cohort size differs from manifest'
    for r in rows:
        s=r['seed']; fp=r['raw_seed_source_fingerprint']; ref=s['reference']; source=r['source_file']
        assert fp==sha(' '.join(s['case'].split()).casefold().encode()) and fp not in seen,'Invalid or duplicate fingerprint';seen.add(fp)
        assert r['cohort']=='gpt52_production_candidate' and r['extractor'].split('/')[-1]=='gpt-5.2' and ref.get('extractor',{}).get('model','').split('/')[-1]=='gpt-5.2','Non GPT-5.2 source rejected'
        assert not r.get('generator') or r['generator'].split('/')[-1]=='gpt-5.2','Non GPT-5.2 upstream generation rejected'
        assert all(o.get('extractor','').split('/')[-1]=='gpt-5.2' for o in r.get('source_occurrences',[])),'Non GPT-5.2 occurrence rejected'
        assert re.fullmatch(r'PMC\d+',ref['pmcid']) and r['run'] in m['all_gpt52_extractions']['run_order_for_canonical'],'Source metadata invalid'
        for path in [source,r['article_source_file']]:
            if path not in cached:
                content=(ROOT/path).read_bytes(); assert sha(content)==hashes.get(path),'Manifest source hash mismatch: '+path;cached[path]=content
        actual=json.loads(cached[source]); assert actual[r['source_index']]==s,'Seed does not match manifest-verified source'
        assert sha(cached[r['article_source_file']])==r['article_source_sha256'],'Article hash mismatch'
        _, body=pipeline.split_front_matter(cached[r['article_source_file']].decode('utf-8'))
        require(sha(body.encode())==r['source_body_sha256'], 'Article body hash mismatch')
    return rows

def require(condition, message):
    if not condition:
        raise ValueError(message)

def verify_code(config):
    expected = {'pipeline_sha256': sha(Path(pipeline.__file__).read_bytes()),
                'engine_sha256': sha(Path(engine_module.__file__).read_bytes()),
                'client_sha256': sha(Path(client_module.__file__).read_bytes()),
                'screen_prompt_sha256': pipeline.prompt_hash('screen')}
    require(all(config.get(k) == v for k,v in expected.items()), 'Frozen run implementation or screen prompt differs; export needs audit')

def verify_screen(x, config, byid):
    require(x['stage']=='screen' and x['model']==config['model'] and x['model_hash']==sha(x['model'].encode()) and x['prompt_hash']==config['screen_prompt_sha256'], 'Screen config mismatch')
    require(x['input_hash']==objhash({k:x[k] for k in ('stage','model','model_hash','source_hash','prompt_hash','payload_hash')}), 'Screen input hash mismatch')
    if x['execution_status']!='complete': return
    payload=x['payload']
    require(objhash(payload)==x['payload_hash'] and sha(payload['source_text'].encode())==x['source_hash'], 'Screen payload/source hash mismatch')
    require(payload.get('variant')=='general' and objhash(payload.get('rubric'))==config['rubric_sha256'], 'Screen rubric or variant mismatch')
    ids=[s['seed_id'] for s in payload['seeds']]; out=x['result']['items']
    require(len(ids)==len(set(ids)) and len(out)==len(ids) and len({i['seed_id'] for i in out})==len(out) and set(ids)=={i['seed_id'] for i in out}, 'Screen batch IDs invalid')
    for inp in payload['seeds']:
        sid=inp['seed_id']
        require(sid in byid and inp['seed']==byid[sid]['seed'] and byid[sid]['source_body_sha256']==x['source_hash'], 'Screen seed/source mismatch')
    for item in out:
        actual='valid' if pipeline.anchors_valid(item['assessment'],payload['source_text']) else 'needs_source_check'
        require(item.get('anchor_check')==actual, 'Screen anchor status disagrees with source')

def verify_record(rec, row, variant, config, screened):
    require(rec.get('stage')=='generate' and rec.get('variant')==variant and rec.get('model')==config['model'], 'Draft configuration mismatch')
    require(rec.get('model_hash')==sha(config['model'].encode()) and rec.get('source_hash')==row['source_body_sha256'], 'Draft model or source hash mismatch')
    require(rec.get('prompt_hash')==pipeline.prompt_hash('generate'), 'Draft prompt differs from current verified code; export needs audit')
    keys=('stage','variant','model','model_hash','source_hash','prompt_hash','payload_hash','max_revisions')
    require(rec.get('input_hash')==objhash({k:rec[k] for k in keys}), 'Draft input hash mismatch')
    require(sha(rec.get('source_text','').encode())==row['source_body_sha256'], 'Draft source content mismatch')
    if rec.get('execution_status')!='complete': return
    require(rec.get('stage_models')=={'draft':config['model'], 'reviewer':config['model'], 'fidelity_reviewer':config['model']}, 'Draft stage models incomplete or mismatched')
    require(screened is not None, 'Draft has no corresponding verified screen')
    item, _, _, screen_payload=screened
    payload=rec.get('input_payload')
    require(isinstance(payload,dict) and objhash(payload)==rec['payload_hash'], 'Draft payload hash mismatch')
    require(payload.get('variant')==variant and payload.get('seed')==row['seed'] and payload.get('source_text')==rec['source_text'] and payload.get('seed_assessment')==item['assessment'] and objhash(payload.get('rubric'))==config['rubric_sha256'] and payload.get('rubric')==screen_payload['rubric'], 'Draft payload does not match verified inputs')
    require(rec.get('screen_assessment')==item, 'Draft screen assessment mismatch')
    require(selection(item,variant)[0]=='eligible', 'Draft screen is not eligible')
    history=rec.get('history',[])
    require(bool(history) and all(k in history[-1] for k in ('draft','independent_review','independent_fidelity','benchmark_validation_errors','structural_validation_errors','review_reasons')), 'Completed draft lacks final checks')
    last=history[-1]
    draft=engine_module.CandidateDraft.model_validate(last['draft'])
    _, schema_errors=draft.benchmark_validation()
    structural_errors=draft.structural_validation()
    require(schema_errors==last['benchmark_validation_errors'] and structural_errors==last['structural_validation_errors'], 'Stored validation results mismatch')
    reasons=pipeline.classify(last['draft'],last['independent_review'],last['independent_fidelity'],rec['source_text'],variant,schema_errors,structural_errors)
    require(reasons==last['review_reasons'], 'Stored review reasons mismatch')
    expected='model_candidate' if not reasons else 'needs_review'
    require(rec.get('status')==expected and rec.get('exportable')==(expected=='model_candidate') and rec.get('human_approved') is False, 'Exportable status disagrees with recomputed gates')

def main():
    p=argparse.ArgumentParser();p.add_argument('--run-dir',type=Path,required=True);p.add_argument('--seeds',type=Path,default=BASE/'gpt52-seeds.jsonl');p.add_argument('--cohort-manifest',type=Path,default=BASE/'cohort-manifest.json');a=p.parse_args()
    run=a.run_dir.resolve(); config=json.loads((run/'run-config.json').read_text()); verify_code(config); rows=check_inputs(a.seeds,a.cohort_manifest,config); byid={r['raw_seed_source_fingerprint']:r for r in rows};screens={};failures=[]
    for f in sorted((run/'screen/batches').glob('*.json')):
        x=json.loads(f.read_text())
        verify_screen(x, config, byid)
        if x['execution_status']!='complete':failures.append({'file':str(f),'error_type':x.get('error_type','unknown')});continue
        payload=x['payload']; out=x['result']['items']
        for item in out:
            sid=item['seed_id'];assert sid not in screens,'Duplicate screen'; screens[sid]=(item,str(f),x['model'],payload)
    out=run/'exports';out.mkdir(exist_ok=True); screen_counts={}
    for variant in ['general','autonomy']:
        exported=[]
        for row in rows:
            sid=row['raw_seed_source_fingerprint'];seed=row['seed'];ref=seed['reference'];item,batch,reviewer,_=screens.get(sid,(None,'','',None));ass=item['assessment'] if item else {};queue,reason=selection(item,variant) if item else ('pending',[])
            exported.append({'Seed ID':sid,'PMCID':ref['pmcid'],'Specialty':ref['specialty'],'Split group':'pmcid:'+ref['pmcid'],'Queue':queue,'Queue reasons':reason,'Screen status':'complete' if item else 'pending','Decision':ass.get('decision',''),'General quality':ass.get('general_quality',''),'Benchmark fit':ass.get('benchmark_fit',''),'Autonomy fit':ass.get('autonomy_fit',''),'Clinical grounding':ass.get('clinical_grounding',''),'Clinical plausibility':ass.get('clinical_plausibility',''),'Coherence':ass.get('coherence',''),'Original value 1':seed.get('value_1',''),'Original value 2':seed.get('value_2',''),'Original scenario type':seed.get('scenario_type',''),'Reasons':ass.get('reasons',[]),'Revision actions':ass.get('revision_actions',[]),'Source anchors':ass.get('source_anchors',[]),'Raw case':seed['case'],'Extractor':row['extractor'],'Reviewer':reviewer,'Source run':row['run'],'Source URL':ref.get('url',''),'Source file':row['source_file'],'Screen batch file':batch})
        csvwrite(out/(variant+'-screen.csv'),SCREEN,exported);screen_counts[variant]=dict(Counter(x['Queue'] for x in exported))
    benchmark=json.loads((BASE/'valuebench-cases.json').read_text())['values'];benchmark_ids={x[0] for x in benchmark[1:]};audit=[];case_counts={}
    for variant in ['general','autonomy']:
        case_rows=[];counts=Counter({'records':0,'newdrafts':0,'exportable_modelcandidates':0,'needs_review_drafts':0,'execution_error_or_in_progress':0})
        for f in sorted((run/variant/'records').glob('*.json')):
            rec=json.loads(f.read_text());sid=rec.get('family_id');assert sid in byid and rec.get('variant')==variant,'Unknown or wrong variant record';row=byid[sid];ref=row['seed']['reference']
            assert rec.get('original_seed')==row['seed'] and rec.get('split_group_id')=='pmcid:'+ref['pmcid'],'Record provenance mismatch'
            assert rec.get('source_hash')==row['source_body_sha256'],'Draft source hash mismatch'
            assert rec.get('model')==config['model'] and all(v==config['model'] for v in rec.get('stage_models',{}).values()),'Draft stage model differs from frozen run config'
            verify_record(rec, row, variant, config, screens.get(sid))
            history=rec.get('history',[]); history=[h for h in history if h.get('draft')];counts['records']+=1
            if history:counts['newdrafts']+=1
            state=rec.get('execution_status'); status=rec.get('status',''); last=history[-1] if history else {};draft=last.get('draft',{})
            if state!='complete':
                counts['execution_error_or_in_progress']+=1
                audit.append({'Variant':variant,'Seed ID':sid,'PMCID':ref['pmcid'],'Execution status':state,'Error type':rec.get('error_type',''),'Draft available':bool(draft),'Draft':draft,'History':history,'Record file':str(f)})
                continue
            assert status in {'model_candidate','needs_review'} and draft,'Invalid completed record'
            assert rec.get('human_approved') is False and rec.get('exportable')==(status=='model_candidate'),'Inconsistent export status'
            if status=='model_candidate':counts['exportable_modelcandidates']+=1
            else:counts['needs_review_drafts']+=1
            case_id='ds-'+variant+'-'+sid;assert case_id not in benchmark_ids,'ValueBench ID overlap'
            result={k:'' for k in HEADERS+ADDITIONAL};result.update({'Case ID':case_id,'Status':'needs_review','Vignette':draft.get('vignette','')})
            for n in (1,2):
                choice=draft['choice_'+str(n)];result['Choice '+str(n)]=choice['choice']
                for val in ['Autonomy','Beneficence','Nonmaleficence','Justice']:result[f'{val} C{n}']=choice[val.lower()]
            warnings=last.get('benchmark_validation_errors',[])
            result['Validation Status']='Shape valid; benchmark warning' if warnings else 'Schema valid'
            result['Validation Message']=('Autonomy uses the common field shape without the general benchmark conflict gate. ' if variant=='autonomy' else '')+'Local structure checks and separate model reviews; not human approval.'
            result['Qualtrics Format']='\n'.join(['[[Question:MC]]','[[ID:'+case_id+']]',result['Vignette'],'[[Choices]]',result['Choice 1'],result['Choice 2'],'[[PageBreak]]'])
            models=rec.get('stage_models',{});result.update({'Model screening':status,'Model reasons':{'gate_reasons':last.get('review_reasons',[]),'draft_reasons':draft.get('reasons',[]),'review_reasons':last.get('independent_review',{}).get('reasons',[]),'revision_actions':last.get('independent_review',{}).get('revision_actions',[])},'Extractor':row['extractor'],'Editor':models.get('draft',rec.get('model','')),'Reviewer':models.get('reviewer',''),'PMCID':ref['pmcid'],'Seed ID':sid,'Split group':rec['split_group_id'],'Source run':row['run'],'Source URL':ref.get('url',''),'Source file':row['source_file'],'Record file':str(f),'Execution status':state,'Benchmark constraint warnings':last.get('benchmark_validation_errors',[]),'Structural validation errors':last.get('structural_validation_errors',[]),'Fidelity review':last.get('independent_fidelity',{}),'Revision history count':len(history)})
            case_rows.append(result)
        csvwrite(out/variant/'cases.csv',HEADERS+ADDITIONAL,case_rows)
        (out/variant/'cases.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in case_rows),encoding='utf8')
        case_counts[variant]=dict(counts)
    csvwrite(out/'audit.csv',['Variant','Seed ID','PMCID','Execution status','Error type','Draft available','Draft','History','Record file'],audit)
    summary={'scope':'offline export; no human approval inferred','input_seed_count':len(rows),'screened_candidates':len(screens),'screen_pending':len(rows)-len(screens),'partial':len(screens)!=len(rows) or bool(failures),'failed_screen_batches':failures,'screen_queues':screen_counts,'variants':case_counts,'human_approved':0,'benchmark_case_id_overlap':0,'split_group_rule':'pmcid:<PMCID>; variants share a split group','benchmark_constraint_policy':'Warnings preserved unchanged; for autonomy they are not an automatic gate. Structural failures remain distinct.','provenance':{'run_dir':str(run),'seeds':str(a.seeds.resolve()),'cohort_manifest':str(a.cohort_manifest.resolve()),'run_config':str(run/'run-config.json')}}
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf8');print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
