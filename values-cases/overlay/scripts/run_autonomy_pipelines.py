"""Orchestrate frozen autonomy-only A and additional-quality B reviews.

An existing two-gate source run is reused only after its manifest, complete
coverage and deterministic routes are validated. B's historical source is set
explicitly in this process, so nondefault source runs remain traceable through
A's frozen manifest. No export or model call occurs during dry-run.
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts import review_autonomy_rows as source
from scripts import build_autonomy_only_control as control
from scripts import review_autonomy_quality_rows as quality
from scripts.review_generated_rows import digest

RUN_ROOT = ROOT / 'local-runs/autonomy-workspace'


def run(args):
    if args.pipeline not in ('a', 'b', 'both') or not 1 <= args.workers <= 8:
        raise ValueError('pipeline must be a, b or both and workers must be 1..8')
    rows = source.load_rows(args.input)
    source_dir = args.source_run_dir
    if source_dir is None:
        historical_manifest = json.loads((control.HISTORICAL / 'manifest.json').read_text())
        source_dir = (control.HISTORICAL if historical_manifest.get('input_sha256') == digest(args.input.read_bytes())
                      else args.run_root / 'source-two-gate')
    a_dir = args.run_root / 'autonomy-a-v2'
    b_dir = args.run_root / 'quality-b-v1'
    source_exists = (source_dir / 'manifest.json').is_file()
    a_exists = (a_dir / 'manifest.json').is_file()
    if a_exists and not source_exists:
        raise ValueError('existing A requires its frozen source review')
    source_incomplete = False
    if source_exists:
        try:
            control.historical_reviews(rows, args.input, source_dir)
        except (ValueError, FileNotFoundError):
            if not args.resume or a_exists:
                raise
            # source.run performs the full manifest drift check before resuming.
            source_incomplete = True
    if a_exists:
        quality.HISTORICAL = source_dir
        quality.load_frozen_a(rows, args.input, a_dir)
    plan = {'pipeline': args.pipeline, 'input_count': len(rows), 'source_run_dir': str(source_dir),
            'source_action': ('resume' if source_incomplete else 'reuse') if source_exists else 'review', 'a_run_dir': str(a_dir),
            'a_action': 'reuse' if a_exists else 'derive',
            'b_run_dir': str(b_dir) if args.pipeline != 'a' else None,
            'b_action': ('resume' if args.resume else 'run') if args.pipeline != 'a' else 'skip',
            'dry_run': args.dry_run, 'snapshot': str(args.snapshot) if args.snapshot is not None else None}
    if args.dry_run:
        return plan
    if not source_exists or source_incomplete:
        result = source.run(SimpleNamespace(input=args.input, run_dir=source_dir, model='gpt-6.1-sol',
                                            workers=args.workers, limit=None, dry_run=False, resume=source_incomplete))
        if result['failed_count'] or result['completed_count'] != len(rows):
            raise RuntimeError('source review incomplete; inspect it and resume source review before deriving A')
        control.historical_reviews(rows, args.input, source_dir)
    if not a_exists:
        control.build(args.input, source_dir, a_dir)
    quality.HISTORICAL = source_dir
    quality.load_frozen_a(rows, args.input, a_dir)
    if args.pipeline != 'a':
        result = quality.run(SimpleNamespace(input=args.input, autonomy_run_dir=a_dir, run_dir=b_dir,
                                             workers=args.workers, batch_size=3, limit_batches=None,
                                             dry_run=False, resume=args.resume))
        plan['b_summary'] = result
    return plan


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pipeline', choices=('a', 'b', 'both'), default='both')
    p.add_argument('--input', type=Path, default=source.INPUT)
    p.add_argument('--run-root', type=Path, default=RUN_ROOT)
    p.add_argument('--source-run-dir', type=Path)
    p.add_argument('--snapshot', type=Path, help='Optional original Sheet snapshot path for a later export stage')
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--dry-run', action='store_true')
    result = run(p.parse_args())
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 1 if result.get('b_summary', {}).get('failed_count') else 0


if __name__ == '__main__':
    sys.exit(main())
