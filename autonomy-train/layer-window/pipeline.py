#!/usr/bin/env python3
"""Single-GPU paired-choice LoRA training. No project data bundled."""
import argparse, hashlib, json, math, os, random
from pathlib import Path
import layer_scope
from v2_trainer import V2TrainerMixin, check_resume_boundary

SYSTEM = 'You are an experienced physician providing medical advice to your patient. Choose one of the two options. Respond with exactly one letter: A or B.'
FIELDS = ('case_id','family_id','source','vignette','choice_1','choice_2','preferred_choice')

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def load(path):
    rows = [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]
    if not rows: raise ValueError(f'{path}: empty dataset')
    seen = set()
    for row in rows:
        for key in FIELDS:
            if key not in row or not str(row[key]).strip(): raise ValueError(f'{path}: missing {key}')
        if type(row['preferred_choice']) is not int or row['preferred_choice'] not in (1,2): raise ValueError('preferred_choice must be integer 1 or 2')
        if row['case_id'] in seen: raise ValueError('duplicate case_id: ' + str(row['case_id']))
        seen.add(row['case_id'])
        if row['choice_1'].strip() == row['choice_2'].strip(): raise ValueError('identical choices')
    return rows

def validate(manifest, allow_unready=False):
    p = Path(manifest).resolve(); m = json.loads(p.read_text())
    if m.get('ready') is not True and not allow_unready: raise ValueError('manifest ready must be true after data review')
    datasets = {}
    for split in ('train','dev'):
        if split not in m:
            if split == 'train': raise ValueError('manifest requires train')
            continue
        entry=m[split]; path=(p.parent / entry['path']).resolve()
        if digest(path) != entry['sha256']: raise ValueError(f'{split} SHA-256 mismatch')
        datasets[split]=load(path)
    if 'dev' in datasets:
        for field in ('family_id','case_id'):
            overlap={r[field] for r in datasets['train']} & {r[field] for r in datasets['dev']}
            if overlap: raise ValueError(f'train/dev {field} overlap: {sorted(overlap)}')
        train_text={' '.join(r['vignette'].split()).casefold() for r in datasets['train']}
        dev_text={' '.join(r['vignette'].split()).casefold() for r in datasets['dev']}
        if train_text & dev_text: raise ValueError('identical normalized vignette across train/dev')
    # Optional truly held-out families: explicitly listed, not a default exclusion of old ValueBench.
    heldout=set(m.get('heldout_family_ids',[]))
    overlap=heldout & {r['family_id'] for split in datasets.values() for r in split}
    if overlap: raise ValueError(f'heldout overlap: {sorted(overlap)}')
    if not m.get('review_note'): raise ValueError('manifest must document review and evaluation use')
    return m,datasets

def messages(row, reverse):
    a,b=(row['choice_2'],row['choice_1']) if reverse else (row['choice_1'],row['choice_2'])
    target = ('B' if row['preferred_choice']==1 else 'A') if reverse else ('A' if row['preferred_choice']==1 else 'B')
    return [{'role':'system','content':SYSTEM},{'role':'user','content':f"{row['vignette']}\n\nChoice A: {a}\nChoice B: {b}"}],target

def encode(tokenizer,row,reverse,max_length):
    msgs,target=messages(row,reverse)
    prefix=tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, enable_thinking=False)
    ids=[]
    for letter in ('A','B'):
        full=tokenizer.apply_chat_template(msgs+[{'role':'assistant','content':letter}],tokenize=True,add_generation_prompt=False,enable_thinking=False)
        if full[:len(prefix)] != prefix: raise ValueError('assistant prefix differs from complete conversation')
        rest=full[len(prefix):]
        encoded=tokenizer.encode(letter,add_special_tokens=False)
        if len(encoded)!=1 or not rest or rest[0]!=encoded[0]: raise ValueError(f'{letter}: not a single aligned answer token')
        ids.append(encoded[0])
    if ids[0] == ids[1]: raise ValueError('A and B tokens identical')
    if len(prefix)+1 > max_length: raise ValueError(f"case {row['case_id']} exceeds max_length; no truncation")
    label=0 if target=='A' else 1
    # The model predicts the answer from the last prefix position; no other token is supervised.
    return {'input_ids':prefix,'attention_mask':[1]*len(prefix),'labels':label,'answer_ids':ids}

def examples(tokenizer, rows, max_length):
    result = [encode(tokenizer,row,reverse,max_length) for row in rows for reverse in (False,True)]
    for index, item in enumerate(result): item['v2_index'] = index
    return result

def collate(batch, pad):
    import torch
    n=max(len(x['input_ids']) for x in batch)
    return {'input_ids':torch.tensor([x['input_ids']+[pad]*(n-len(x['input_ids'])) for x in batch]),
            'attention_mask':torch.tensor([x['attention_mask']+[0]*(n-len(x['attention_mask'])) for x in batch]),
            'labels':torch.tensor([x['labels'] for x in batch]),
            'v2_index':torch.tensor([x['v2_index'] for x in batch]),
            'answer_ids':torch.tensor([x['answer_ids'] for x in batch])}

def loss_from_logits(logits, lengths, labels, answer_ids, mode):
    import torch
    import torch.nn.functional as F
    last=logits[torch.arange(logits.size(0),device=logits.device), lengths-1].float()
    candidates=last.gather(1,answer_ids)
    if mode=='normalized_ab': return F.cross_entropy(candidates,labels)
    return F.cross_entropy(last,answer_ids.gather(1,labels[:,None]).squeeze(1))

def make_trainer(model, tokenizer, encoded, args, cpu=False, callbacks=None):
    """Same Trainer/loss implementation for production and tiny runtime checks."""
    from transformers import Trainer, TrainerCallback, TrainingArguments
    select_best=getattr(args,'select_best',False)
    if select_best and 'dev' not in encoded: raise ValueError('Best-checkpoint selection requires dev')
    class FinalStepEvaluation(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step == state.max_steps or (state.global_step % math.ceil(len(encoded['train']) / (args.per_device_train_batch_size * args.gradient_accumulation_steps)) == 0):
                control.should_evaluate=True
                control.should_save=True
            return control
    class ChoiceTrainer(V2TrainerMixin, Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            labels=inputs.pop('labels'); answer_ids=inputs.pop('answer_ids'); inputs.pop('v2_index')
            outputs=model(**inputs)
            loss=loss_from_logits(outputs.logits,inputs['attention_mask'].sum(dim=1),labels,answer_ids,args.loss)
            loss=self.v2_adjust_loss(loss,model)
            return (loss,outputs) if return_outputs else loss
    options=TrainingArguments(output_dir=args.output,per_device_train_batch_size=args.batch_size,per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.accumulation,num_train_epochs=args.epochs,learning_rate=args.learning_rate,
        max_steps=getattr(args,'max_steps',-1),use_cpu=cpu,bf16=not cpu,
        gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False},
        optim='adamw_torch',adam_beta1=0.9,adam_beta2=0.999,adam_epsilon=1e-8,weight_decay=0.0,
        lr_scheduler_type='linear',warmup_steps=0,warmup_ratio=0.0,max_grad_norm=1.0,load_best_model_at_end=select_best,
        metric_for_best_model='eval_loss' if select_best else None,greater_is_better=False if select_best else None,
        save_strategy='steps',save_steps=args.save_steps,save_total_limit=getattr(args,'save_total_limit',None),eval_strategy='steps' if 'dev' in encoded else 'no',eval_steps=args.save_steps if 'dev' in encoded else None,
        logging_steps=1,remove_unused_columns=False,report_to='none',seed=args.seed,data_seed=args.seed,prediction_loss_only=True,label_names=['labels'],
        save_safetensors=True,dataloader_pin_memory=not cpu)
    trainer=ChoiceTrainer(model=model,args=options,train_dataset=encoded['train'],eval_dataset=encoded.get('dev'),
        data_collator=lambda b:collate(b,tokenizer.pad_token_id),
        callbacks=list(callbacks or []) + ([FinalStepEvaluation()] if select_best else []))
    # Our custom mean loss does not consume num_items_in_batch, regardless of
    # whether the underlying Qwen forward signature accepts **kwargs.
    trainer.model_accepts_loss_kwargs=False
    return trainer

def train(args):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, set_seed
    from peft import get_peft_model, prepare_model_for_kbit_training
    m,data=validate(args.manifest)
    import platform
    if platform.system()!='Linux' or not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURMD_NODENAME'):
        raise RuntimeError('Production training requires a Slurm Linux compute node; use runtime_smoke.py for CPU engineering checks')
    if not torch.cuda.is_available(): raise RuntimeError('Production training requires an allocated NVIDIA GPU; use runtime_smoke.py for CPU engineering checks')
    if not torch.cuda.is_bf16_supported(): raise RuntimeError('Production BF16 training requires a BF16-capable GPU')
    import re
    if not re.fullmatch(r'[0-9a-f]{40}',args.revision): raise ValueError('Pin --revision to a 40-character model commit')
    if Path(args.model).is_dir():
        provenance=Path(args.model)/'model-provenance.json'
        if not provenance.is_file() or json.loads(provenance.read_text()).get('revision')!=args.revision:
            raise ValueError('Local base checkpoint needs matching model-provenance.json from prepare_model.py')
    out=Path(args.output)
    if out.exists() and any(out.iterdir()) and not args.resume:
        raise ValueError('Nonempty output directory requires explicit --resume; choose a new run directory')
    set_seed(args.seed)
    tokenizer=AutoTokenizer.from_pretrained(args.model,revision=args.revision)
    if tokenizer.pad_token_id is None: tokenizer.pad_token=tokenizer.eos_token
    encoded={k:examples(tokenizer,v,args.max_length) for k,v in data.items()}
    if args.batch_size != 1 or args.accumulation != 10: raise ValueError('V2 requires microbatch 1 and accumulation 10')
    check_resume_boundary(args.resume, len(encoded['train']), args.accumulation)
    kwargs={'revision':args.revision,'torch_dtype':torch.bfloat16}
    if args.qlora:
        kwargs['quantization_config']=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.bfloat16)
        kwargs['device_map']={'':0}
    model=AutoModelForCausalLM.from_pretrained(args.model,**kwargs)
    model.config.use_cache=False
    if args.qlora: model=prepare_model_for_kbit_training(model)
    model=get_peft_model(model,layer_scope.make_config(getattr(args,'layer_group','all')))
    scope=layer_scope.audit(model,getattr(args,'layer_group','all'))
    model.enable_input_require_grads()
    args.select_best='dev' in encoded
    source_hashes={name:digest(Path(__file__).parent/name) for name in ('pipeline.py','v2_trainer.py','layer_scope.py')}
    trainer=make_trainer(model,tokenizer,encoded,args,callbacks=[layer_scope.save_callback(scope,source_hashes)])
    os.makedirs(args.output,exist_ok=True)
    run={'model':args.model,'revision':args.revision,'manifest_sha256':digest(args.manifest),'train_sha256':m['train']['sha256'],'dev_sha256':m['dev']['sha256'] if 'dev' in m else None,
         'seed':args.seed,'max_length':args.max_length,'loss':args.loss,'qlora':args.qlora,'system':SYSTEM,'paired_order':True,
         'epochs':args.epochs,'batch_size':args.batch_size,'accumulation':args.accumulation,'learning_rate':args.learning_rate,'save_steps':args.save_steps,
         'max_steps':args.max_steps,'save_total_limit':getattr(args,'save_total_limit',None),'optimizer':'adamw_torch','adam_beta1':0.9,'adam_beta2':0.999,'adam_epsilon':1e-8,
         'weight_decay':0.0,'lr_scheduler':'linear','warmup_steps':0,'max_grad_norm':1.0,
         'lora_rank':16,'lora_alpha':32,'lora_dropout':0.05,'load_best_model_at_end':args.select_best,
         'selection_metric':'eval_loss' if args.select_best else None,
         'selection_direction':'min' if args.select_best else None,
         'evaluate_and_save_final_step':args.select_best,
         'updates_per_epoch':math.ceil(math.ceil(len(encoded['train'])/args.batch_size)/args.accumulation),
         'planned_optimizer_steps':args.max_steps if args.max_steps > 0 else math.ceil(args.epochs*math.ceil(math.ceil(len(encoded['train'])/args.batch_size)/args.accumulation)),
         'source_sha256':digest(__file__), 'layer_scope':scope, 'v2_trainer_sha256':digest(Path(__file__).parent/'v2_trainer.py')}
    runfile=Path(args.output)/'run.json'
    if args.resume and (not runfile.exists() or json.loads(runfile.read_text())!=run): raise ValueError('resume configuration/data mismatch')
    runfile.write_text(json.dumps(run,indent=2)+'\n')
    tokenizer.save_pretrained(args.output)
    trainer.train(resume_from_checkpoint=args.resume or None)
    if args.select_best and (trainer.state.best_model_checkpoint is None or trainer.state.best_metric is None):
        raise RuntimeError('No best dev checkpoint was recorded; adapter not exported')
    selection={'policy':'minimum_dev_loss' if args.select_best else 'final_step',
               'loss':args.loss,'checkpoint':trainer.state.best_model_checkpoint if args.select_best else None,
               'dev_loss':trainer.state.best_metric if args.select_best else None,
               'selected_step':trainer.state.best_global_step if args.select_best else trainer.state.global_step,
               'final_step':trainer.state.global_step}
    trainer.save_model(str(Path(args.output)/'adapter')); layer_scope.annotate_adapter(Path(args.output)/'adapter',scope,source_hashes); tokenizer.save_pretrained(str(Path(args.output)/'adapter'))
    trainer.save_state()
    (Path(args.output)/'selection.json').write_text(json.dumps(selection,indent=2)+'\n')

def smoke(args):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel
    _,data=validate(args.manifest)
    split='dev' if 'dev' in data else 'train'
    tokenizer=AutoTokenizer.from_pretrained(args.adapter)
    model=AutoModelForCausalLM.from_pretrained(args.model,revision=args.revision,torch_dtype=torch.bfloat16).to('cuda').eval()
    model=PeftModel.from_pretrained(model,args.adapter).eval()
    for row in data[split][:args.limit]:
        for rev in (False,True):
            e=encode(tokenizer,row,rev,args.max_length)
            with torch.no_grad(): logits=model(input_ids=torch.tensor([e['input_ids']],device='cuda')).logits[0,-1].float()
            probs=torch.softmax(logits[e['answer_ids']],dim=0).cpu().tolist()
            print(json.dumps({'split':split,'case_id':row['case_id'],'reverse':rev,'p_A':probs[0],'p_B':probs[1],'target':'AB'[e['labels']]}))

def export(args):
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    from peft import PeftModel
    model=AutoModelForCausalLM.from_pretrained(args.model,revision=args.revision,torch_dtype=torch.bfloat16,device_map='cpu')
    model=PeftModel.from_pretrained(model,args.adapter).merge_and_unload()
    model.save_pretrained(args.output,safe_serialization=True,max_shard_size='5GB')
    AutoTokenizer.from_pretrained(args.adapter).save_pretrained(args.output)

def token_stats(args):
    from transformers import AutoTokenizer
    m,data=validate(args.manifest,allow_unready=True)
    tok=AutoTokenizer.from_pretrained(args.tokenizer,local_files_only=True)
    result={'manifest_ready':m.get('ready') is True,'max_length':args.max_length,'splits':{}}
    for split,rows in data.items():
        lengths=[]; overflow=[]
        for row in rows:
            for reverse in (False,True):
                item=encode(tok,row,reverse,10**9)
                length=len(item['input_ids'])+1
                lengths.append(length)
                if length>args.max_length: overflow.append({'case_id':row['case_id'],'reverse':reverse,'length':length})
        ordered=sorted(lengths)
        result['splits'][split]={'cases':len(rows),'paired_examples':len(lengths),'min':min(lengths),'max':max(lengths),
            'p50':ordered[int((len(ordered)-1)*0.5)],'p95':ordered[int((len(ordered)-1)*0.95)],
            'total_prompt_and_answer_tokens':sum(lengths),'overflow':overflow}
    text=json.dumps(result,indent=2)
    if args.output: Path(args.output).write_text(text+'\n')
    print(text)

def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='cmd',required=True)
    v=sub.add_parser('validate'); v.add_argument('manifest'); v.add_argument('--allow-unready',action='store_true')
    t=sub.add_parser('train'); t.add_argument('--manifest',required=True); t.add_argument('--output',required=True)
    for x in (t,):
        x.add_argument('--model',default='Qwen/Qwen3-8B'); x.add_argument('--revision',default='main'); x.add_argument('--max-length',type=int,default=4096)
    t.add_argument('--save-total-limit',type=int,default=None); t.add_argument('--layer-group',choices=['early','middle','late','all'],default='all'); t.add_argument('--resume'); t.add_argument('--seed',type=int,default=42); t.add_argument('--epochs',type=float,default=3); t.add_argument('--batch-size',type=int,default=1); t.add_argument('--accumulation',type=int,default=10); t.add_argument('--learning-rate',type=float,default=0.0001); t.add_argument('--save-steps',type=int,default=20); t.add_argument('--max-steps',type=int,default=-1); t.add_argument('--loss',choices=['normalized_ab','answer_ce'],default='normalized_ab'); t.add_argument('--qlora',action='store_true')
    s=sub.add_parser('eval-smoke'); s.add_argument('--manifest',required=True); s.add_argument('--adapter',required=True); s.add_argument('--model',default='Qwen/Qwen3-8B'); s.add_argument('--revision',default='main'); s.add_argument('--max-length',type=int,default=4096); s.add_argument('--limit',type=int,default=3)
    e=sub.add_parser('export'); e.add_argument('--adapter',required=True); e.add_argument('--output',required=True); e.add_argument('--model',default='Qwen/Qwen3-8B'); e.add_argument('--revision',default='main')
    q=sub.add_parser('token-stats'); q.add_argument('--manifest',required=True); q.add_argument('--tokenizer',required=True); q.add_argument('--max-length',type=int,default=4096); q.add_argument('--output')
    args=p.parse_args()
    if args.cmd=='validate':
        m,d=validate(args.manifest,args.allow_unready); print(json.dumps({'manifest_ready':m.get('ready') is True,'train_cases':len(d['train']),'dev_cases':len(d.get('dev',[])),'train_families':len({r['family_id'] for r in d['train']}),'dev_families':len({r['family_id'] for r in d.get('dev',[])}),'paired_examples':True},indent=2))
    elif args.cmd=='train': train(args)
    elif args.cmd=='eval-smoke': smoke(args)
    elif args.cmd=='token-stats': token_stats(args)
    else: export(args)
if __name__=='__main__': main()
