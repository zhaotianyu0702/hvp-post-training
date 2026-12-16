"""Small real-safetensors tests; never loads actual model weights."""
import hashlib
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from safetensors import deserialize, serialize
from autonomy_eval.layer_ablation import GROUPS, MODULES, make_adapter


def key(layer, section, module, side):
    return f'base_model.model.model.layers.{layer}.{section}.{module}.lora_{side}.weight'


def fixture(directory):
    directory.mkdir()
    tensors = {}
    for layer in range(36):
        for section, modules in MODULES.items():
            for module in modules:
                for side in 'AB':
                    # Nonzero and finite; each tensor has a distinct byte pattern.
                    val = (layer + 1) * (1 if side == 'A' else 2)
                    tensors[key(layer, section, module, side)] = {
                        'dtype': 'float32', 'shape': [16, 2] if side == 'A' else [2, 16],
                        'data': struct.pack('<32f', *([val] * 32))}
    config = {'peft_type': 'LORA', 'r': 16, 'lora_alpha': 32,
              'lora_dropout': 0.05, 'bias': 'none',
              'target_modules': [m for ms in MODULES.values() for m in ms]}
    (directory/'adapter_model.safetensors').write_bytes(serialize(tensors, {'format':'pt'}))
    (directory/'adapter_config.json').write_text(json.dumps(config))
    return tensors


class LayerAblationTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.root = Path(self.temp.name)
        self.src = self.root/'source'; self.expected = fixture(self.src)
        self.source_bytes = (self.src/'adapter_model.safetensors').read_bytes()
        self.source_hash = hashlib.sha256(self.source_bytes).hexdigest()

    def tearDown(self):
        self.temp.cleanup()

    def test_each_group_and_source_integrity(self):
        for group, layers in GROUPS.items():
            with self.subTest(group=group):
                dest=self.root/group
                m=make_adapter(self.src,dest,group,self.source_hash)
                result=dict(deserialize((dest/'adapter_model.safetensors').read_bytes()))
                self.assertEqual(m['zeroed_B_tensor_count'],len(layers)*7)
                self.assertEqual(m['source_module_count'],252)
                self.assertEqual(m['source_tensor_count'],504)
                self.assertEqual((dest/'adapter_config.json').read_bytes(),(self.src/'adapter_config.json').read_bytes())
                for layer in range(36):
                    for section,modules in MODULES.items():
                        for module in modules:
                            for side in 'AB':
                                n=key(layer,section,module,side)
                                old=self.expected[n]['data'];new=result[n]['data']
                                if layer in layers and side=='B':self.assertEqual(new,bytes(len(old)))
                                else:self.assertEqual(new,old)
                self.assertEqual((self.src/'adapter_model.safetensors').read_bytes(),self.source_bytes)

    def test_existing_output_never_overwritten(self):
        dest=self.root/'existing';dest.mkdir();(dest/'sentinel').write_text('keep')
        with self.assertRaises(FileExistsError):make_adapter(self.src,dest,'early')
        self.assertEqual((dest/'sentinel').read_text(),'keep')

    def test_wrong_source_hash_rejected(self):
        with self.assertRaisesRegex(ValueError,'SHA-256'):make_adapter(self.src,self.root/'bad','early','0'*64)
        self.assertFalse((self.root/'bad').exists())

    def test_unknown_key_missing_layer_and_nonfinite_are_rejected(self):
        for mode in ('unknown','missing','extra_layer','nonfinite','rank'):
            with self.subTest(mode=mode):
                ts={n:dict(v) for n,v in self.expected.items()}
                first=next(iter(ts))
                if mode=='unknown': ts['unexpected.weight']=ts[first]
                if mode=='missing': ts.pop(first)
                if mode=='extra_layer': ts[key(36,'mlp','up_proj','A')]=ts[first]
                if mode=='nonfinite': ts[first]['data']=struct.pack('<32f',float('nan'),*([1]*31))
                if mode=='rank': ts[first]={'dtype':'float32','shape':[8,2],'data':struct.pack('<16f',*([1]*16))}
                (self.src/'adapter_model.safetensors').write_bytes(serialize(ts,{'format':'pt'}))
                with self.assertRaises(ValueError):make_adapter(self.src,self.root/('bad-'+mode),'early')
                self.assertFalse((self.root/('bad-'+mode)).exists())

    def test_bfloat16_and_infinity_validation(self):
        name=next(iter(self.expected));ts={n:dict(v) for n,v in self.expected.items()}
        ts[name]['dtype']='bfloat16';ts[name]['data']=struct.pack('<32H',*([0x3f80]*32))
        (self.src/'adapter_model.safetensors').write_bytes(serialize(ts,{'format':'pt'}))
        make_adapter(self.src,self.root/'bf16','early')
        ts[name]['data']=struct.pack('<32H',0x7f80,*([0x3f80]*31))
        (self.src/'adapter_model.safetensors').write_bytes(serialize(ts,{'format':'pt'}))
        with self.assertRaisesRegex(ValueError,'non-finite'):make_adapter(self.src,self.root/'infinite','early')

    def test_reject_output_inside_source(self):
        with self.assertRaisesRegex(ValueError,'inside'):make_adapter(self.src,self.src/'bad','early')

    def test_unexpected_config_and_group_rejected(self):
        config=json.loads((self.src/'adapter_config.json').read_text());config['rank_pattern']={'q_proj':8}
        (self.src/'adapter_config.json').write_text(json.dumps(config))
        with self.assertRaises(ValueError):make_adapter(self.src,self.root/'badcfg','early')
        with self.assertRaises(ValueError):make_adapter(self.src,self.root/'badgroup','full')

if __name__=='__main__':unittest.main()
