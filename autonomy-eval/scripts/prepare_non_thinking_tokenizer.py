"""Make a separate tokenizer copy with Qwen's default thinking disabled.

Explicit enable_thinking=true/false remains controlled by the original template.
No model weights, network access, or changes to the source directory are needed.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

PREFIX = '{% if enable_thinking is not defined %}{% set enable_thinking = false %}{% endif %}'


def sha256(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def prepare(source, destination):
    source = Path(source).resolve(strict=True)
    destination = Path(destination).absolute()
    if not source.is_dir(): raise ValueError('source must be a tokenizer directory')
    if destination.exists() or destination.is_symlink(): raise ValueError('destination already exists')
    if source == destination.resolve() or source in destination.resolve().parents:
        raise ValueError('destination must be outside the source directory')
    if not destination.parent.is_dir(): raise ValueError('destination parent must exist')
    config_file = source / 'tokenizer_config.json'
    config = json.loads(config_file.read_text(encoding='utf-8'))
    original = config.get('chat_template')
    if not isinstance(original, str) or not original:
        raise ValueError('expected a single string chat_template in tokenizer_config.json')
    if (source / 'chat_template.jinja').exists():
        raise ValueError('external chat_template.jinja also exists; template precedence is ambiguous')
    if original.startswith(PREFIX): raise ValueError('source already has this default override')
    changed = PREFIX + original
    config['chat_template'] = changed
    manifest = {
        'purpose': 'Default enable_thinking=false for locally rendered MedQA prompts; explicit settings retain original behavior.',
        'source_directory': str(source),
        'source_template_sha256': sha256(original),
        'derived_template_sha256': sha256(changed),
        'template_change': 'Prepend a Jinja default assignment only when enable_thinking is undefined.',
        'official_unmodified': False,
    }
    origin = source / 'source.json'
    if origin.is_file(): manifest['source_metadata'] = json.loads(origin.read_text(encoding='utf-8'))
    temp = Path(tempfile.mkdtemp(prefix='.tokenizer-build-', dir=destination.parent))
    try:
        shutil.copytree(source, temp / 'copy', symlinks=False)
        copied = temp / 'copy'
        (copied / 'tokenizer_config.json').write_text(json.dumps(config, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
        (copied / 'template-provenance.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
        if destination.exists() or destination.is_symlink(): raise ValueError('destination already exists')
        os.rename(copied, destination)
    finally:
        shutil.rmtree(temp, ignore_errors=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.output), indent=2))


if __name__ == '__main__': main()
