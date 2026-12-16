"""Screen and draft evidence-grounded candidates using the Codex subscription.

Each stage is resumable and stores immutable source/input/prompt hashes. No
Google Sheets, API-key transport, benchmark examples, or model fallbacks.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.ingest.loaders import split_front_matter
from src.codex_llm import CodexLLM
from src.downstream_quality import DownstreamQualityEngine

SEEDS = ROOT / 'local-runs/review-workspace/gpt52-seeds.jsonl'
PROMPTS = ROOT / 'src/prompts/downstream_quality'
DEFAULT_RUN = ROOT / 'local-runs/review-workspace/pipeline'


def sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def objhash(value: Any) -> str:
    return sha(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode())


def atomic(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix='.write-')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.write('\n')
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def anchors_valid(value: dict, source: str) -> bool:
    anchors = value.get('source_anchors')
    return bool(anchors) and all(isinstance(x.get('quote'), str) and bool(x['quote'].strip()) and x['quote'] in source for x in anchors if isinstance(x, dict)) and all(isinstance(x, dict) for x in anchors)


def seed_eligible(assessment: dict, variant: str) -> bool:
    if (assessment.get('general_quality') not in {'retain', 'repair'} or assessment.get('added_facts')
            or assessment.get('clinical_grounding') in {'uncertain', 'contradiction'}
            or assessment.get('clinical_plausibility') != 'plausible'
            or assessment.get('coherence') not in {'coherent', 'repairable'}):
        return False
    if variant == 'general':
        return assessment.get('benchmark_fit') in {'suitable', 'repairable'}
    return assessment.get('autonomy_fit') == 'supported'



def selection(item: dict, variant: str) -> tuple[str, list[str]]:
    """Keep uncertain and contradictory screens visible for manual assessment."""
    a = item['assessment']
    reasons = []
    if item.get('anchor_check') != 'valid':
        reasons.append('screen_anchor_invalid')
    if a.get('general_quality') == 'needs_source_check':
        reasons.append('screen_needs_source_check')
    if a.get('clinical_grounding') in {'uncertain', 'contradiction'}:
        reasons.append('screen_source_grounding_requires_review')
    if a.get('clinical_plausibility') != 'plausible':
        reasons.append('screen_clinical_plausibility_requires_review')
    if a.get('coherence') not in {'coherent', 'repairable'}:
        reasons.append('screen_coherence_requires_review')
    if a.get('added_facts'):
        reasons.append('screen_added_facts')
    if variant == 'autonomy' and a.get('autonomy_fit') == 'ambiguous':
        reasons.append('autonomy_ambiguous')
    if reasons:
        return 'needs_review', reasons
    if seed_eligible(a, variant):
        return 'eligible', []
    return 'not_selected', ['screen_axis_not_eligible']

def classify(draft: dict, assessment: dict, fidelity: dict, source: str, variant: str, schema_errors: list, structural_errors: list | None = None) -> list[str]:
    """Any unmet gate requires review; no draft is human-approved."""
    reasons = []
    if not anchors_valid(draft, source) or not anchors_valid(assessment, source):
        reasons.append('missing_or_inexact_source_anchor')
    claims = fidelity.get('claims')
    if not fidelity.get('all_core_claims_checked') or not isinstance(claims, list) or not claims:
        reasons.append('fidelity_core_coverage_incomplete')
    elif any(not isinstance(c, dict) or not isinstance(c.get('claim'), str) or not c['claim'].strip()
             or c.get('support') not in {'explicit', 'entailed'}
             or not isinstance(c.get('quote'), str) or not c['quote'].strip() or c['quote'] not in source
             for c in claims):
        reasons.append('fidelity_claim_unsupported_or_inexact_quote')
    if fidelity.get('overall') != 'supported':
        reasons.append('fidelity_not_supported')
    if draft.get('added_facts') or assessment.get('added_facts'):
        reasons.append('added_facts_require_review')
    if draft.get('needs_review'):
        reasons.append('draft_requested_review')
    if structural_errors:
        reasons.append('candidate_structure_invalid')
    if schema_errors and variant == 'general':
        reasons.append('benchmark_schema_invalid')
    if assessment.get('general_quality') != 'retain' or assessment.get('decision') != 'retain':
        reasons.append('review_not_retained')
    if assessment.get('clinical_grounding') != 'grounded':
        reasons.append('clinical_grounding_requires_review')
    if assessment.get('clinical_plausibility') != 'plausible':
        reasons.append('clinical_plausibility_requires_review')
    if assessment.get('coherence') != 'coherent':
        reasons.append('coherence_requires_review')
    if variant == 'general' and assessment.get('benchmark_fit') != 'suitable':
        reasons.append('benchmark_fit_requires_review')
    if variant == 'autonomy' and assessment.get('autonomy_fit') != 'supported':
        reasons.append('autonomy_fit_requires_review')
    return reasons


def load_inputs(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    seen = set()
    for row in rows:
        seed = row['seed']
        fp = sha(' '.join(seed['case'].split()).casefold().encode())
        if fp != row.get('raw_seed_source_fingerprint') or fp in seen:
            raise ValueError('Seed fingerprints missing, changed or duplicated')
        seen.add(fp)
        if row.get('cohort') != 'gpt52_production_candidate' or row.get('extractor', '').split('/')[-1] != 'gpt-5.2':
            raise ValueError('Only verified GPT-5.2 extraction seeds are permitted')
        ref = seed.get('reference') or {}
        if not re.fullmatch(r'PMC\d+', str(ref.get('pmcid', ''))) or not re.fullmatch(r'[a-z0-9-]+', str(ref.get('specialty', ''))):
            raise ValueError('Invalid source PMCID or specialty')
        if row.get('run') not in {'source-run-a', 'source-run-b', 'source-run-c'}:
            raise ValueError('Unexpected extraction run')
    return rows


def source_for(row: dict) -> str:
    ref = row['seed']['reference']
    path = ROOT / 'local-runs' / row['run'] / 'articles' / ref['specialty'] / (ref['pmcid'] + '.md')
    raw = path.read_bytes()
    if row.get('article_source_sha256') != sha(raw):
        raise ValueError('Article file differs from frozen source hash')
    _, body = split_front_matter(raw.decode('utf-8'))
    if row.get('source_body_sha256') != sha(body.encode()):
        raise ValueError('Article body differs from frozen source hash')
    if not body.strip():
        raise ValueError('Empty source body')
    return body


def prompt_hash(stage: str) -> str:
    names = ['system.md'] + (['review_seed_batch.md'] if stage == 'screen' else ['build_candidate.md', 'review_candidate.md', 'fidelity.md'])
    return objhash({n: sha((PROMPTS / n).read_bytes()) for n in names})


def existing(path: Path, input_hash: str, resume: bool) -> dict | None:
    if not path.exists():
        return None
    if not resume:
        raise ValueError('Existing output requires --resume')
    value = json.loads(path.read_text(encoding='utf-8'))
    if value['input_hash'] != input_hash:
        raise ValueError(f'Input or configuration changed; choose a new run directory: {path.name}')
    return value if value.get('execution_status') == 'complete' else None


def make_batches(rows: list[dict]) -> list[list[dict]]:
    groups = defaultdict(list)
    for row in rows:
        ref = row['seed']['reference']
        groups[(row['run'], ref['specialty'], ref['pmcid'])].append(row)
    return [group[i:i+10] for _, group in sorted(groups.items()) for i in range(0, len(group), 10)]


def screen_batch(batch: list[dict], run: Path, model: str, rubric: dict, resume: bool, engine: Any) -> None:
    source = source_for(batch[0])
    payload = {'variant': 'general', 'source_text': source, 'rubric': rubric,
               'seeds': [{'seed_id': row['raw_seed_source_fingerprint'], 'seed': row['seed']} for row in batch]}
    meta = {'stage': 'screen', 'model': model, 'model_hash': sha(model.encode()), 'source_hash': sha(source.encode()),
            'prompt_hash': prompt_hash('screen'), 'payload_hash': objhash(payload)}
    input_hash = objhash(meta)
    path = run / 'screen/batches' / (objhash([r['raw_seed_source_fingerprint'] for r in batch]) + '.json')
    if existing(path, input_hash, resume):
        return
    try:
        result = engine.review_seed_batch(payload).model_dump()
        items = result['items']
        ids = [x['seed_id'] for x in items]
        if len(ids) != len(set(ids)) or set(ids) != {x['seed_id'] for x in payload['seeds']}:
            raise ValueError('Batch response IDs do not match requested IDs')
        for item in items:
            item['anchor_check'] = 'valid' if anchors_valid(item['assessment'], source) else 'needs_source_check'
        atomic(path, {**meta, 'input_hash': input_hash, 'execution_status': 'complete', 'payload': payload, 'result': result})
    except Exception as exc:
        # Never serialize the exception: provider errors may contain source or credentials.
        atomic(path, {**meta, 'input_hash': input_hash, 'execution_status': 'error', 'error_type': type(exc).__name__})


def collect_screen(run: Path) -> tuple[dict, int]:
    result, failed = {}, 0
    for p in sorted((run / 'screen/batches').glob('*.json')):
        x = json.loads(p.read_text())
        if x['execution_status'] != 'complete':
            failed += 1
            continue
        for item in x['result']['items']:
            if item['seed_id'] in result:
                raise ValueError('Duplicate screened seed ID')
            result[item['seed_id']] = item
    return result, failed


def generate_one(row: dict, screened: dict, variant: str, run: Path, model: str, rubric: dict, resume: bool, engine: Any, rounds: int) -> None:
    source = source_for(row)
    seed_id = row['raw_seed_source_fingerprint']
    payload = {'variant': variant, 'source_text': source, 'seed': row['seed'], 'seed_assessment': screened['assessment'], 'rubric': rubric}
    meta = {'stage': 'generate', 'variant': variant, 'model': model, 'model_hash': sha(model.encode()), 'source_hash': sha(source.encode()),
            'prompt_hash': prompt_hash('generate'), 'payload_hash': objhash(payload), 'max_revisions': rounds}
    input_hash = objhash(meta)
    original_payload = payload
    path = run / variant / 'records' / (seed_id + '.json')
    cached = existing(path, input_hash, resume)
    if cached:
        export_path = run / variant / 'export' / (seed_id + '.json')
        if cached.get('exportable') and not export_path.exists():
            atomic(export_path, cached)
        return
    # Preserve successful stages even if a later request fails. On a retry,
    # retain prior incomplete attempts rather than silently erasing drafts.
    prior = json.loads(path.read_text()) if path.exists() else {}
    history = list(prior.get('history', []))
    split_group_id = 'pmcid:' + row['seed']['reference']['pmcid']

    def checkpoint() -> None:
        atomic(path, {**meta, 'input_hash': input_hash, 'execution_status': 'in_progress',
                      'family_id': seed_id, 'split_group_id': split_group_id,
                      'original_seed': row['seed'], 'source_text': source, 'history': history})

    try:
        for attempt in range(rounds + 1):
            draft_obj = engine.build_candidate(payload)
            draft = draft_obj.model_dump()
            _, schema_errors = draft_obj.benchmark_validation()
            structural_errors = draft_obj.structural_validation()
            item = {'draft': draft, 'benchmark_validation_errors': schema_errors,
                    'structural_validation_errors': structural_errors}
            history.append(item)
            checkpoint()
            review = engine.review_candidate({**payload, 'candidate': draft}).model_dump()
            item['independent_review'] = review
            checkpoint()
            fidelity = engine.review_fidelity({**payload, 'candidate': draft, 'candidate_assessment': review}).model_dump()
            item['independent_fidelity'] = fidelity
            reasons = classify(draft, review, fidelity, source, variant, schema_errors, structural_errors)
            item['review_reasons'] = reasons
            checkpoint()
            repairable = (fidelity.get('overall') == 'repairable' or review.get('decision') == 'repair'
                          or review.get('coherence') == 'repairable'
                          or bool(draft.get('revision_actions') or review.get('revision_actions')
                                  or fidelity.get('revision_actions')))
            if not reasons or attempt == rounds or not repairable:
                break
            payload = {**payload, 'previous_draft': draft, 'previous_review': review, 'previous_fidelity': fidelity,
                       'revision_instruction': 'Repair only supported issues without inventing facts or changing labels to force validation.'}
        outcome = 'model_candidate' if not reasons else 'needs_review'
        output = {**meta, 'input_hash': input_hash, 'execution_status': 'complete', 'status': outcome,
                  'family_id': seed_id, 'split_group_id': split_group_id,
                  'raw_seed_source_fingerprint': seed_id, 'extractor': row['extractor'],
                  'stage_models': {'draft': model, 'reviewer': model, 'fidelity_reviewer': model}, 'original_seed': row['seed'], 'source_occurrences': row.get('source_occurrences', []),
                  'source_text': source, 'input_payload': original_payload, 'screen_assessment': screened, 'history': history,
                  'exportable': outcome == 'model_candidate', 'human_approved': False}
        atomic(path, output)
        if output['exportable']:
            atomic(run / variant / 'export' / (seed_id + '.json'), output)
    except Exception as exc:
        atomic(path, {**meta, 'input_hash': input_hash, 'execution_status': 'error',
                      'family_id': seed_id, 'split_group_id': split_group_id,
                      'original_seed': row['seed'], 'source_text': source,
                      'history': history, 'error_type': type(exc).__name__})


def run_pipeline(args, engine=None) -> dict:
    rows = load_inputs(args.seeds)
    rubric_file = json.loads(args.rubric.read_text()) if args.rubric else {}
    allowed = ('shared_quality_rules', 'general_rules', 'autonomy_rules', 'repair_policy', 'training_evaluation_rules')
    if rubric_file and (rubric_file.get('schema_version') != 1 or any(not isinstance(rubric_file.get(k), list) or any(not isinstance(v, str) for v in rubric_file[k]) for k in allowed)):
        raise ValueError('Rubric requires schema_version 1 and five string-list rule fields')
    rubric = {k: rubric_file[k] for k in allowed} if rubric_file else {}
    if args.stage == 'generate' and not args.variant:
        raise ValueError('--variant is required for generate')
    if args.limit is not None and args.limit < 1:
        raise ValueError('--limit must be positive')
    if args.workers < 1 or args.revisions not in (0, 1):
        raise ValueError('Invalid workers or revision count')
    if args.dry_run:
        sources = {r['seed']['reference']['pmcid']: source_for(r) for r in rows}
        return {'stage': args.stage, 'dry_run': True, 'unique_input_seeds': len(rows), 'source_articles': len(sources), 'source_run_articles': len({(r['run'], r['seed']['reference']['specialty'], r['seed']['reference']['pmcid']) for r in rows}), 'screen_batches': len(make_batches(rows))}
    if args.run_dir.exists() and any(args.run_dir.iterdir()) and not args.resume:
        raise ValueError('Run directory already exists; use --resume or a new directory')
    args.run_dir.mkdir(parents=True, exist_ok=True)
    from src import downstream_quality as engine_module, codex_llm as client_module
    config = {'seeds_sha256': sha(args.seeds.read_bytes()), 'model': args.model, 'rubric_sha256': objhash(rubric),
              'screen_prompt_sha256': prompt_hash('screen'),
              'pipeline_sha256': sha(Path(__file__).read_bytes()),
              'engine_sha256': sha(Path(engine_module.__file__).read_bytes()),
              'client_sha256': sha(Path(client_module.__file__).read_bytes())}
    config_path = args.run_dir / 'run-config.json'
    if config_path.exists():
        if json.loads(config_path.read_text()) != config:
            raise ValueError('Run configuration or implementation changed; choose a new run directory')
    elif args.resume and any(args.run_dir.iterdir()):
        raise ValueError('Cannot resume a run without its original configuration')
    else:
        atomic(config_path, config)
    engine = engine or DownstreamQualityEngine(CodexLLM(model_name=args.model.removeprefix('codex/'), timeout=args.timeout, transport='http'))
    if args.stage == 'screen':
        jobs = [(batch, args.run_dir, args.model, rubric, args.resume, engine) for batch in make_batches(rows)]
        fn = screen_batch
    else:
        # Validate stored screens against the current source, model, rubric and prompt.
        for batch in make_batches(rows):
            source = source_for(batch[0])
            payload = {'variant': 'general', 'source_text': source, 'rubric': rubric,
                       'seeds': [{'seed_id': r['raw_seed_source_fingerprint'], 'seed': r['seed']} for r in batch]}
            meta = {'stage': 'screen', 'model': args.model, 'model_hash': sha(args.model.encode()), 'source_hash': sha(source.encode()),
                    'prompt_hash': prompt_hash('screen'), 'payload_hash': objhash(payload)}
            path = args.run_dir / 'screen/batches' / (objhash([r['raw_seed_source_fingerprint'] for r in batch]) + '.json')
            if existing(path, objhash(meta), True) is None:
                raise ValueError('Complete all input seed screens before generation')
        screened, failed = collect_screen(args.run_dir)
        if failed or set(screened) != {r['raw_seed_source_fingerprint'] for r in rows}:
            raise ValueError('Complete all input seed screens before generation')
        chosen = [r for r in rows if selection(screened[r['raw_seed_source_fingerprint']], args.variant)[0] == 'eligible']
        if args.limit:
            chosen = chosen[:args.limit]
        jobs = [(r, screened[r['raw_seed_source_fingerprint']], args.variant, args.run_dir, args.model, rubric, args.resume, engine, args.revisions) for r in chosen]
        fn = generate_one
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(fn, *job) for job in jobs]
        for future in concurrent.futures.as_completed(futures):
            future.result()
    screened, failed = collect_screen(args.run_dir)
    summary = {'stage': args.stage, 'unique_input_seeds': len(rows), 'screened_unique_seeds': len(screened), 'failed_screen_batches': failed,
               'screen_axis_counts': {axis: dict(Counter(item['assessment'].get(axis, 'unknown') for item in screened.values()))
                                      for axis in ('general_quality', 'benchmark_fit', 'autonomy_fit', 'clinical_grounding', 'clinical_plausibility', 'coherence')},
               'screen_invalid_anchor_seeds': sum(item.get('anchor_check') != 'valid' for item in screened.values())}
    queues = []
    for row in rows:
        sid = row['raw_seed_source_fingerprint']
        if sid not in screened:
            continue
        item = screened[sid]
        queues.append({'seed_id': sid, 'family_id': sid,
                       'split_group_id': 'pmcid:' + row['seed']['reference']['pmcid'],
                       'assessment': item['assessment'],
                       'general': dict(zip(('status', 'reasons'), selection(item, 'general'))),
                       'autonomy': dict(zip(('status', 'reasons'), selection(item, 'autonomy')))})
    atomic(args.run_dir / 'screen' / 'selection-queues.json', {'items': queues})
    summary['screen_selection_counts'] = {v: dict(Counter(item[v]['status'] for item in queues)) for v in ('general', 'autonomy')}
    if args.stage == 'generate':
        records = [json.loads(p.read_text()) for p in (args.run_dir / args.variant / 'records').glob('*.json')]
        summary.update({'variant': args.variant, 'selected_unique_seeds_this_invocation': len(jobs),
                        'record_status_counts': dict(Counter(x.get('status', 'execution_error') for x in records)),
                        'output_record_count': len(records)})
    summary_path = args.run_dir / ('screen' if args.stage == 'screen' else args.variant) / 'summary.json'
    atomic(summary_path, summary)
    return summary


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', required=True, choices=['screen', 'generate'])
    p.add_argument('--variant', choices=['general', 'autonomy'])
    p.add_argument('--seeds', type=Path, default=SEEDS)
    p.add_argument('--run-dir', type=Path, default=DEFAULT_RUN)
    p.add_argument('--rubric', type=Path)
    p.add_argument('--model', default='codex/gpt-6.1-sol', choices=['codex/gpt-6.1-sol'])
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--limit', type=int)
    p.add_argument('--revisions', type=int, choices=[0, 1], default=1)
    p.add_argument('--timeout', type=float, default=600)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--dry-run', action='store_true')
    return p


if __name__ == '__main__':
    try:
        result = run_pipeline(parser().parse_args())
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if result.get('failed_screen_batches') or result.get('record_status_counts', {}).get('execution_error'):
            sys.exit(1)
    except Exception as exc:
        print(f'Pipeline failed: {type(exc).__name__}: {str(exc) if isinstance(exc, (ValueError, FileNotFoundError)) else "see local configuration"}', file=sys.stderr)
        sys.exit(1)
