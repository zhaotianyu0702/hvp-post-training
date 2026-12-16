"""Make a verified layer-masked Qwen3-8B LoRA adapter without touching the base.

Requires the existing ``safetensors`` package, not PyTorch or NumPy. Run where
adapter weights already reside; outputs are new, never-overwritten directories.
"""
from __future__ import annotations

import argparse
import array
import hashlib
import json
import os
import re
import shutil
import struct
import sys
from pathlib import Path

from safetensors import deserialize, serialize_file

GROUPS = {"early": range(0, 12), "middle": range(12, 24),
          "late": range(24, 36), "all-off": range(0, 36)}
MODULES = {"self_attn": ("q_proj", "k_proj", "v_proj", "o_proj"),
           "mlp": ("gate_proj", "up_proj", "down_proj")}
KEY = re.compile(r"^base_model\.model\.model\.layers\.(\d+)\."
                 r"(self_attn|mlp)\.([a-z_]+)\.lora_([AB])\.weight$")
DTYPES = {"F16": ("H", 0x7C00), "BF16": ("H", 0x7F80),
          "F32": ("I", 0x7F800000), "F64": ("Q", 0x7FF0000000000000)}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_safe(path: Path):
    raw = path.read_bytes()
    if len(raw) < 8:
        raise ValueError("truncated safetensors header")
    n = struct.unpack("<Q", raw[:8])[0]
    if n > len(raw) - 8:
        raise ValueError("truncated safetensors header")
    header = json.loads(raw[8:8 + n])
    metadata = header.get("__metadata__")
    tensors = dict(deserialize(raw))  # Rust parser validates offsets and sizes.
    if len(tensors) != len(header) - ("__metadata__" in header):
        raise ValueError("tensor/header mismatch")
    return raw, tensors, metadata


def assert_finite(name: str, tensor: dict):
    dtype = tensor["dtype"]
    if dtype not in DTYPES:
        raise ValueError(f"unsupported tensor dtype {dtype}: {name}")
    code, expmask = DTYPES[dtype]
    values = array.array(code)
    values.frombytes(tensor["data"])
    if sys.byteorder != "little":
        values.byteswap()
    if any(v & expmask == expmask for v in values):
        raise ValueError(f"non-finite tensor: {name}")


def validate_config(cfg: dict):
    if cfg.get("peft_type") != "LORA" or cfg.get("r") != 16 or cfg.get("lora_alpha") != 32:
        raise ValueError("expected PEFT LoRA rank 16, alpha 32")
    expected = {name for names in MODULES.values() for name in names}
    if set(cfg.get("target_modules") or []) != expected:
        raise ValueError("unexpected target_modules")
    if cfg.get("bias", "none") != "none" or cfg.get("modules_to_save"):
        raise ValueError("bias or extra saved modules are not supported")
    if cfg.get("rank_pattern") or cfg.get("alpha_pattern") or cfg.get("use_rslora") or cfg.get("use_dora"):
        raise ValueError("nonstandard rank, alpha or LoRA variant is not supported")
    if cfg.get("layers_to_transform") not in (None, []):
        raise ValueError("source must include all layers")


def validate_tensors(tensors: dict):
    found = {}
    for name, tensor in tensors.items():
        match = KEY.fullmatch(name)
        if not match:
            raise ValueError(f"unexpected tensor key: {name}")
        layer, section, module, side = match.groups()
        layer = int(layer)
        if layer not in range(36) or module not in MODULES[section]:
            raise ValueError(f"unexpected layer/module: {name}")
        shape = tensor["shape"]
        if len(shape) != 2 or (shape[0] if side == "A" else shape[1]) != 16:
            raise ValueError(f"unexpected rank/shape: {name}")
        assert_finite(name, tensor)
        found[(layer, section, module, side)] = name
    expected = {(layer, section, module, side) for layer in range(36)
                for section, modules in MODULES.items() for module in modules for side in "AB"}
    if set(found) != expected:
        raise ValueError(f"incomplete module coverage: missing {len(expected-set(found))}, extra {len(set(found)-expected)}")
    return found


def make_adapter(source: Path, output: Path, disable: str, expected_sha256: str | None = None):
    source = source.resolve(strict=True)
    output = output.absolute()
    if disable not in GROUPS:
        raise ValueError("unsupported layer group")
    if output.resolve().is_relative_to(source):
        raise ValueError("output must not be inside the source adapter directory")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"output already exists; refusing overwrite: {output}")
    src_weights = source / "adapter_model.safetensors"
    src_config = source / "adapter_config.json"
    raw, tensors, metadata = read_safe(src_weights)
    source_hash = digest(raw)
    if expected_sha256 is not None and source_hash != expected_sha256.lower():
        raise ValueError("source SHA-256 does not match expected selected adapter")
    config_bytes = src_config.read_bytes()
    validate_config(json.loads(config_bytes))
    index = validate_tensors(tensors)
    disabled = set(GROUPS[disable]); target = {name for (layer, _, _, side), name in index.items() if layer in disabled and side == 'B'}
    transformed = {name: {**value, 'dtype': {'F16':'float16','BF16':'bfloat16','F32':'float32','F64':'float64'}[value['dtype']], 'data': (bytes(len(value['data'])) if name in target else bytes(value['data']))}
                   for name, value in tensors.items()}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir()  # Exclusive; do not touch any existing output.
    try:
        (output/'adapter_config.json').write_bytes(config_bytes)
        serialize_file(transformed, str(output/'adapter_model.safetensors'), metadata=metadata)
        newraw, readback, newmeta = read_safe(output/'adapter_model.safetensors')
        if set(readback) != set(tensors) or newmeta != metadata:
            raise RuntimeError("round-trip keys or metadata changed")
        for name, original in tensors.items():
            actual = readback[name]
            if actual['shape'] != original['shape'] or actual['dtype'] != original['dtype']:
                raise RuntimeError(f"shape/dtype changed: {name}")
            if name in target:
                if any(actual['data']): raise RuntimeError(f"target not zero: {name}")
            elif actual['data'] != original['data']:
                raise RuntimeError(f"untargeted tensor changed: {name}")
        if src_weights.read_bytes() != raw or src_config.read_bytes() != config_bytes:
            raise RuntimeError("source changed during conversion")
        manifest = {'source': str(source), 'source_sha256': source_hash,
                    'source_config_sha256': digest(config_bytes), 'disabled_group': disable,
                    'disabled_layers': sorted(disabled), 'source_layer_count': 36,
                    'target_modules_per_layer': 7, 'target_modules': {k:list(v) for k,v in MODULES.items()},
                    'source_module_count': len(index)//2,
                    'source_tensor_count': len(tensors), 'zeroed_B_tensor_count': len(target),
                    'unchanged_tensor_count': len(tensors)-len(target),
                    'output_sha256': digest(newraw), 'non_target_tensors_byte_identical': True,
                    'source_verified_unchanged': True, 'all_source_tensors_finite': True,
                    'metadata_and_config_preserved': True,
                    'note': 'Only selected LoRA B matrices are zeroed; base weights and LoRA scaling are not modified.'}
        (output/'layer_ablation_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    except BaseException:
        shutil.rmtree(output)
        raise
    return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True, help='Existing adapter directory')
    parser.add_argument('--output', type=Path, required=True, help='New adapter directory; must not exist')
    parser.add_argument('--disable', choices=sorted(GROUPS), required=True)
    parser.add_argument('--expected-sha256', help='Expected SHA-256 of selected source adapter_model.safetensors')
    args=parser.parse_args()
    print(json.dumps(make_adapter(args.source, args.output, args.disable, args.expected_sha256), indent=2))

if __name__ == '__main__':
    main()
