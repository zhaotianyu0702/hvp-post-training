"""Exercise all windows using a small real Qwen3/PEFT model, no model weights."""
import json
import sys
import tempfile
import copy
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'layer-window'))
import torch
from peft import get_peft_model, PeftModel
from safetensors.torch import load_file
from transformers import Qwen3Config, Qwen3ForCausalLM
import layer_scope
import pipeline
import dpo

def test_windows():
    assert pipeline.layer_scope is layer_scope and dpo.layer_scope is layer_scope
    torch.set_num_threads(1)
    counts=[]
    for group in ('early', 'middle', 'late'):
        torch.manual_seed(42)
        config=Qwen3Config(vocab_size=64,hidden_size=16,intermediate_size=32,num_hidden_layers=36,
            num_attention_heads=2,num_key_value_heads=1,head_dim=8,max_position_embeddings=32,use_cache=False)
        base=Qwen3ForCausalLM(config)
        reload_base=copy.deepcopy(base)
        model=get_peft_model(base,layer_scope.make_config(group))
        scope=layer_scope.audit(model,group)
        assert scope['layers']==list(layer_scope.GROUPS[group])
        assert scope['adapted_modules']==84
        counts.append(scope['trainable_parameters'])
        frozen={n:p.detach().clone() for n,p in model.named_parameters() if not p.requires_grad}
        loss=model(input_ids=torch.tensor([[1,2,3,4]]),labels=torch.tensor([[1,2,3,4]])).loss
        loss.backward()
        grads=[p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
        assert torch.isfinite(loss) and grads and all(torch.isfinite(g).all() for g in grads)
        assert any(g.abs().max().item()>0 for g in grads)
        torch.optim.SGD([p for p in model.parameters() if p.requires_grad],lr=0.01).step()
        assert all(torch.equal(dict(model.named_parameters())[n],v) for n,v in frozen.items())
        model.eval()
        with torch.no_grad():expected=model(input_ids=torch.tensor([[1,2,3,4]])).logits
        with tempfile.TemporaryDirectory() as tmp:
            model.save_pretrained(tmp)
            weights=load_file(str(Path(tmp)/'adapter_model.safetensors'))
            assert len(weights)==168 and all('lora_' in key for key in weights)
            original_config=(Path(tmp)/'adapter_config.json').read_bytes()
            layer_scope.annotate_adapter(tmp,scope,{'test':'identity'})
            saved=json.loads((Path(tmp)/'adapter_config.json').read_text())
            assert saved['layers_to_transform']==list(layer_scope.GROUPS[group])
            assert (Path(tmp)/'adapter_config.json').read_bytes()==original_config
            assert json.loads((Path(tmp)/'layer_training_provenance.json').read_text())['scope']==scope
            loaded=PeftModel.from_pretrained(reload_base,tmp,is_trainable=True).eval()
            assert layer_scope.audit(loaded,group)==scope
            with torch.no_grad():actual=loaded(input_ids=torch.tensor([[1,2,3,4]])).logits
            assert torch.equal(expected,actual)
    assert len(set(counts))==1
    print('all windows passed; equal trainable parameters:', counts[0])

if __name__=='__main__': test_windows()
