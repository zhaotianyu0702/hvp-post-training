#!/usr/bin/env python3
"""Require both selected V2 adapters and the pinned V2 training manifest."""
import hashlib,json,os,sys
from pathlib import Path
root=Path('/path/to/remote/workspace')
revision='b968826d9c46dd6066d109eabc6255188de91218'
manifest_expected='0eea33473c880dd57b921874f702d77ee037e8ae651d272798de145ca088d112'
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(4*1024*1024),b''): h.update(block)
 return h.hexdigest()
registry=os.environ.get('AUTONOMY_MODEL_CONFIG')
if registry:
 config=json.loads(Path(registry).read_text()); serving=config['serving']; model=Path(serving['base_model_path'])
 if serving['base_model_id'] != 'Qwen/Qwen3-8B' or serving['base_model_revision'] != revision: raise SystemExit('Qwen base identity differs from validated protocol')
 if json.loads((model/'model-provenance.json').read_text()).get('revision') != revision: raise SystemExit('base revision mismatch')
 conditions={c['id']:c for c in config['conditions']}; selected=config['target_conditions']; result={'revision':revision,'adapters':{},'scope':'engineering registry; not a selected-best claim'}
 for cid in selected:
  alias=conditions[cid]['model_alias']
  if alias == 'base': continue
  entry=config['adapters'][alias]
  if not isinstance(entry,dict) or not entry.get('sha256'): raise SystemExit(f'{alias}: explicit path/checkpoint/SHA required')
  path=Path(entry['path']); step=entry.get('checkpoint')
  if not path.is_absolute() or not isinstance(step,int) or path.name != f'checkpoint-{step}': raise SystemExit(f'{alias}: checkpoint path/step mismatch')
  adapter=json.loads((path/'adapter_config.json').read_text())
  if adapter.get('base_model_name_or_path') not in (str(model), str(model.resolve()), serving['base_model_id']): raise SystemExit(f'{alias}: adapter base mismatch')
  if not isinstance(adapter.get('r'),int) or not 0 < adapter['r'] <= 16: raise SystemExit(f'{alias}: unsupported LoRA rank')
  actual=sha(path/'adapter_model.safetensors')
  if actual != entry['sha256']: raise SystemExit(f'{alias}: adapter SHA mismatch')
  result['adapters'][alias]={'path':str(path),'checkpoint':step,'weights_sha256':actual}
 Path(sys.argv[1], 'v2-selection-provenance.json').write_text(json.dumps(result,indent=2)+'\n')
 raise SystemExit(0)
manifest=root/'dataset-v2/manifest.json'
if sha(manifest)!=manifest_expected: raise SystemExit('V2 manifest differs from frozen dataset')
data=json.loads(manifest.read_text())
for split in ('train','dev'):
 if sha(manifest.parent/data[split]['path'])!=data[split]['sha256']: raise SystemExit(f'{split} hash differs')
base=root/'models/Qwen3-8B'/revision
if json.loads((base/'model-provenance.json').read_text()).get('revision')!=revision: raise SystemExit('base revision mismatch')
result={'manifest_sha256':manifest_expected,'revision':revision,'adapters':{}}
for kind,alias in [('ce','autonomy_sft'),('dpo','autonomy_dpo')]:
 run=root/'runs'/f'{kind}-v2'; config=json.loads((run/'run.json').read_text()); selection=json.loads((run/'selection.json').read_text()); state=json.loads((run/'trainer_state.json').read_text())
 if config.get('manifest_sha256')!=manifest_expected or config.get('train_sha256')!=data['train']['sha256'] or config.get('dev_sha256')!=data['dev']['sha256'] or config.get('revision')!=revision: raise SystemExit(f'{kind}: training provenance mismatch')
 if selection.get('final_step')!=204 or state.get('global_step')!=204: raise SystemExit(f'{kind}: training incomplete')
 step=selection.get('selected_step')
 if not isinstance(step,int) or not 0<step<=204: raise SystemExit(f'{kind}: invalid selected step')
 adapter=run/'adapter'; checkpoint=run/f'checkpoint-{step}'
 metadata=json.loads((adapter/'adapter_config.json').read_text())
 if metadata.get('r')!=16: raise SystemExit(f'{kind}: unexpected rank')
 actual=sha(adapter/'adapter_model.safetensors')
 if actual!=sha(checkpoint/'adapter_model.safetensors'): raise SystemExit(f'{kind}: selected checkpoint does not match exported adapter')
 result['adapters'][alias]={'path':str(adapter),'selected_step':step,'weights_sha256':actual,'selection':selection}
Path(sys.argv[1], 'v2-selection-provenance.json').write_text(json.dumps(result,indent=2)+'\n')
