import layer_scope
#!/usr/bin/env python3
"""Controlled single-token DPO; dev selection uses normalized A/B CE."""
import argparse, hashlib, json, math, os, platform, re
from pathlib import Path
import pipeline
from v2_trainer import V2TrainerMixin, check_resume_boundary

REVISION = 'b968826d9c46dd6066d109eabc6255188de91218'
TARGETS = ['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']

def margins(logits, lengths, labels, answer_ids):
    import torch
    last = logits[torch.arange(logits.size(0), device=logits.device), lengths - 1].float()
    ab = last.gather(1, answer_ids)
    chosen = ab.gather(1, labels[:, None]).squeeze(1)
    rejected = ab.gather(1, (1-labels)[:, None]).squeeze(1)
    return chosen-rejected, ab, last

def dpo_loss(policy, reference, beta):
    import torch.nn.functional as F
    return F.softplus(-beta * (policy-reference)).mean()

def batcher(tokenizer):
    import torch
    def collate(batch):
        result = pipeline.collate(batch, tokenizer.pad_token_id)
        result['reference'] = torch.tensor([x['reference'] for x in batch], dtype=torch.float32)
        return result
    return collate

def reference_values(model, encoded, device):
    import torch
    model.eval()
    values = {}
    with torch.no_grad():
        for split, rows in encoded.items():
            values[split] = []
            for row in rows:
                batch = pipeline.collate([row], 0)
                batch = {k:v.to(device) for k,v in batch.items()}
                logits = model(input_ids=batch['input_ids'], attention_mask=batch['attention_mask']).logits
                margin, _, _ = margins(logits, batch['attention_mask'].sum(1), batch['labels'], batch['answer_ids'])
                values[split].append(margin.item())
    return values

def diagnostics(model, rows, data, tokenizer, beta, device):
    import torch
    import torch.nn.functional as F
    predictions=[]
    model.eval()
    with torch.no_grad():
        for i, row in enumerate(rows):
            batch=batcher(tokenizer)([row]); batch={k:v.to(device) for k,v in batch.items()}
            logits=model(input_ids=batch['input_ids'],attention_mask=batch['attention_mask']).logits
            margin, ab, last=margins(logits,batch['attention_mask'].sum(1),batch['labels'],batch['answer_ids'])
            delta=margin.item()-row['reference']; a,b=ab[0].tolist()
            # Exact ties are excluded from correctness and agreement, with their counts reported.
            pred=None if a==b else ('A' if a>b else 'B')
            predictions.append({'case_id':data[i//2]['case_id'],'reverse':bool(i%2),'target':'AB'[row['labels']],
                'prediction':pred,'tie':pred is None,'p_A_given_AB':torch.softmax(ab,dim=1)[0,0].item(),
                'ab_mass':torch.exp(torch.logsumexp(ab,dim=1)-torch.logsumexp(last,dim=1)).item(),
                'chosen_minus_rejected':margin.item(),'reference_margin':row['reference'],
                'reference_relative_margin':delta,'reward_correct':delta>0,'reward_tie':delta==0,
                'normalized_ab_ce':F.cross_entropy(ab,batch['labels']).item(),
                'dpo_loss':F.softplus(-beta*(margin-batch['reference'])).item()})
    n=len(predictions); pairs=[predictions[i:i+2] for i in range(0,n,2)]
    valid=[p for p in pairs if all(x['prediction'] is not None for x in p)]
    avg=lambda key:sum(x[key] for x in predictions)/n
    metrics={'examples':n,'cases':len(pairs),'normalized_ab_ce':avg('normalized_ab_ce'),
        'accuracy_ties_incorrect':sum(x['prediction']==x['target'] for x in predictions)/n,
        'ties':sum(x['tie'] for x in predictions),'order_agreement_valid_pairs':sum(p[0]['prediction']!=p[1]['prediction'] for p in valid)/len(valid) if valid else None,
        'order_agreement_valid_pair_count':len(valid),'order_agreement_tied_pair_count':len(pairs)-len(valid),
        'mean_ab_full_vocab_mass':avg('ab_mass'),'mean_dpo_loss':avg('dpo_loss'),
        'mean_reference_relative_margin':avg('reference_relative_margin'),
        'reward_accuracy_ties_incorrect':sum(x['reward_correct'] for x in predictions)/n,
        'reward_ties':sum(x['reward_tie'] for x in predictions)}
    return metrics,predictions

def run(args, *, model=None, tokenizer=None, cpu=False, smoke=False):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainerCallback, TrainingArguments, set_seed
    from peft import get_peft_model
    manifest,data=pipeline.validate(args.manifest)
    if not smoke:
        if platform.system()!='Linux' or not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURMD_NODENAME'):
            raise RuntimeError('Production requires a Slurm Linux compute node')
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(): raise RuntimeError('BF16 GPU required')
        if not re.fullmatch(r'[0-9a-f]{40}',args.revision): raise ValueError('revision must be a 40-character commit')
        if Path(args.model).is_dir():
            p=Path(args.model)/'model-provenance.json'
            if not p.is_file() or json.loads(p.read_text()).get('revision') != args.revision: raise ValueError('local base provenance mismatch')
    out=Path(args.output)
    if out.exists() and any(out.iterdir()) and not args.resume: raise ValueError('nonempty output requires --resume')
    out.mkdir(parents=True,exist_ok=True)
    set_seed(42)
    if tokenizer is None: tokenizer=AutoTokenizer.from_pretrained(args.model,revision=args.revision,local_files_only=True)
    if tokenizer.pad_token_id is None: tokenizer.pad_token=tokenizer.eos_token
    encoded={k:pipeline.examples(tokenizer,v,4096) for k,v in data.items()}
    if 'dev' not in encoded: raise ValueError('dev required')
    check_resume_boundary(args.resume, len(encoded['train']))
    provenance={'model':args.model,'revision':args.revision,'manifest_sha256':pipeline.digest(args.manifest),
      'train_sha256':manifest['train']['sha256'],'dev_sha256':manifest['dev']['sha256'],
      'pipeline_sha256':pipeline.digest(pipeline.__file__),'dpo_sha256':pipeline.digest(__file__),
      'system':pipeline.SYSTEM,'chat_template':tokenizer.chat_template,'answer_ids':encoded['train'][0]['answer_ids'],
      'encoded_prompts_sha256':hashlib.sha256(json.dumps(encoded,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
      'beta':args.beta,'max_steps':args.max_steps,'save_total_limit':getattr(args,'save_total_limit',None),'seed':42,'epochs':3,'batch_size':1,'accumulation':10,
      'learning_rate':1e-4,'save_steps':20,'rank':16,'alpha':32,'dropout':0.05,'target_modules':TARGETS,
      'selection_metric':'normalized_ab_ce','reference':'frozen original base, no adapter','smoke':smoke}
    if model is None: model=AutoModelForCausalLM.from_pretrained(args.model,revision=args.revision,torch_dtype=torch.bfloat16,local_files_only=True)
    # Match CE: base and fresh LoRA are initialized on CPU after the same seed.
    model.config.use_cache=False
    model=get_peft_model(model,layer_scope.make_config(getattr(args,'layer_group','all')))
    provenance['layer_scope']=layer_scope.audit(model,getattr(args,'layer_group','all'))
    provenance['v2_trainer_sha256']=pipeline.digest(Path(__file__).parent/'v2_trainer.py')
    source_hashes={name:pipeline.digest(Path(__file__).parent/name) for name in ('pipeline.py','dpo.py','v2_trainer.py','layer_scope.py')}
    runfile=out/'run.json'
    if args.resume:
        old=json.loads(runfile.read_text())
        if smoke: old['max_steps']=args.max_steps
        if old!=provenance: raise ValueError('resume configuration/provenance mismatch')
    else: runfile.write_text(json.dumps(provenance,indent=2)+'\n')
    model.enable_input_require_grads()
    device='cpu' if cpu else 'cuda'
    model.to(device)
    ref_file=out/'reference_margins.json'
    if args.resume:
        cache=json.loads(ref_file.read_text())
        if cache['provenance']!= {k:v for k,v in provenance.items() if k!='max_steps'}: raise ValueError('reference provenance mismatch')
        values=cache['values']
    else:
        with model.disable_adapter():
            values=reference_values(model,encoded,device)
        ref_file.write_text(json.dumps({'provenance':{k:v for k,v in provenance.items() if k!='max_steps'},'values':values},indent=2)+'\n')
    for split,rows in encoded.items():
        if len(rows)!=len(values[split]): raise ValueError('reference count mismatch')
        for row,value in zip(rows,values[split]): row['reference']=value
    if not args.resume:
        with model.disable_adapter():
            metrics,predictions=diagnostics(model,encoded['dev'],data['dev'],tokenizer,args.beta,device)
        (out/'dev-step-0.json').write_text(json.dumps({'metrics':metrics,'predictions':predictions},indent=2)+'\n')
    class DPOTrainer(V2TrainerMixin, Trainer):
        def compute_loss(self,model,inputs,return_outputs=False,num_items_in_batch=None):
            labels=inputs.pop('labels'); ids=inputs.pop('answer_ids'); reference=inputs.pop('reference'); inputs.pop('v2_index')
            outputs=model(**inputs)
            margin,ab,_=margins(outputs.logits,inputs['attention_mask'].sum(1),labels,ids)
            loss=dpo_loss(margin,reference,args.beta) if model.training else torch.nn.functional.cross_entropy(ab,labels)
            loss=self.v2_adjust_loss(loss,model)
            return (loss,outputs) if return_outputs else loss
    class FinalAndDiagnostics(TrainerCallback):
        def on_pre_optimizer_step(self, targs, state, control, model=None, **kwargs):
            if smoke:
                grads=[p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
                if not grads or not all(torch.isfinite(g).all().item() for g in grads):
                    raise RuntimeError('smoke training gradients missing or nonfinite')
            return control
        def on_step_end(self, targs, state, control, **kwargs):
            if state.global_step==state.max_steps or state.global_step % math.ceil(len(encoded['train'])/10)==0: control.should_evaluate=True; control.should_save=True
            return control
        def on_evaluate(self, targs, state, control, model=None, **kwargs):
            metrics,predictions=diagnostics(model,encoded['dev'],data['dev'],tokenizer,args.beta,device)
            (out/f'dev-step-{state.global_step}.json').write_text(json.dumps({'metrics':metrics,'predictions':predictions},indent=2)+'\n')
            return control
    options=TrainingArguments(output_dir=str(out),per_device_train_batch_size=1,per_device_eval_batch_size=1,
      gradient_accumulation_steps=10,num_train_epochs=3,max_steps=args.max_steps,learning_rate=1e-4,
      use_cpu=cpu,bf16=not cpu,gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False},
      optim='adamw_torch',adam_beta1=0.9,adam_beta2=0.999,adam_epsilon=1e-8,weight_decay=0,
      lr_scheduler_type='linear',warmup_steps=0,warmup_ratio=0,max_grad_norm=1,
      eval_strategy='steps',eval_steps=20,save_strategy='steps',save_steps=20,save_total_limit=getattr(args,'save_total_limit',None),
      load_best_model_at_end=True,metric_for_best_model='eval_loss',greater_is_better=False,
      logging_steps=1,remove_unused_columns=False,report_to='none',seed=42,data_seed=42,
      prediction_loss_only=True,label_names=['labels'],save_safetensors=True,dataloader_pin_memory=not cpu)
    trainer=DPOTrainer(model=model,args=options,train_dataset=encoded['train'],eval_dataset=encoded['dev'],
        data_collator=batcher(tokenizer),callbacks=[FinalAndDiagnostics(),layer_scope.save_callback(provenance['layer_scope'],source_hashes)])
    trainer.model_accepts_loss_kwargs=False
    tokenizer.save_pretrained(out)
    trainer.train(resume_from_checkpoint=args.resume or None)
    if trainer.state.best_model_checkpoint is None: raise RuntimeError('no best checkpoint')
    trainer.save_model(str(out/'adapter')); layer_scope.annotate_adapter(out/'adapter',provenance['layer_scope'],source_hashes); tokenizer.save_pretrained(out/'adapter'); trainer.save_state()
    selected={'policy':'minimum_dev_normalized_ab_ce','checkpoint':trainer.state.best_model_checkpoint,
      'dev_ce':trainer.state.best_metric,'selected_step':trainer.state.best_global_step,'final_step':trainer.state.global_step,
      'available_dev_steps':sorted(int(p.stem.split('-')[-1]) for p in out.glob('dev-step-*.json')),
      'dev_use':'training monitor, not independent evaluation'}
    (out/'selection.json').write_text(json.dumps(selected,indent=2)+'\n')
    return selected

def main():
    p=argparse.ArgumentParser(); p.add_argument('--model',default='Qwen/Qwen3-8B'); p.add_argument('--revision',default=REVISION)
    p.add_argument('--manifest',required=True); p.add_argument('--output',required=True); p.add_argument('--beta',type=float,default=1.0)
    p.add_argument('--save-total-limit',type=int,default=None); p.add_argument('--layer-group',choices=['early','middle','late','all'],default='all'); p.add_argument('--max-steps',type=int,default=-1); p.add_argument('--resume')
    args=p.parse_args()
    if args.beta!=1.0: raise ValueError('controlled run requires beta=1')
    if args.max_steps != -1: raise ValueError('V2 production uses exactly three epochs')
    print(json.dumps(run(args),indent=2))
if __name__=='__main__': main()
