"""Local planning/reporting and guarded remote execution entry points."""
import argparse
import json
from pathlib import Path
import sys

from .config import PROJECT, load_config, doctor
from .pipeline import build_plan, execute, write_json


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=('doctor','plan','render-o2','run','status','report','archive','smoke','review-export','review-summary'))
    p.add_argument('--config', default=str(PROJECT/'configs/o2.json'))
    p.add_argument('--run-id', default='planned-run')
    p.add_argument('--run-root')
    p.add_argument('--run-dir')
    p.add_argument('--output')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--ratings')
    p.add_argument('--key-file', help='Mac-only key file for independent scoring; never sent to MIT')
    p.add_argument('--scoring-config', help='Optional local, versioned Syco scorer settings')
    p.add_argument('--wait-ready', action='store_true', help='Wait for a submitted Syco server and continue its local relay')
    args = p.parse_args(argv)
    try:
        config = load_config(args.config)
        code = 0
        if args.command == 'doctor':
            result = doctor(config); code = 0 if result['ready'] else 2
        elif args.command == 'plan': result = build_plan(config,args.run_id,args.run_root)
        elif args.command == 'render-o2':
            from .remote import build_submission
            result = build_submission(config, PROJECT)
            if result['issues']: code = 2
            else:
                (PROJECT/'deploy/o2_job.sbatch').write_text(result['sbatch'])
        elif args.command == 'run':
            result = execute(config,args.run_id,args.run_root,args.resume, key_file=args.key_file, scoring_config=args.scoring_config, wait_ready=args.wait_ready); code = 0 if result['status'] in ('complete','scope_complete') else 3
        elif args.command == 'status':
            from .pipeline import read_status
            root = Path(args.run_dir) if args.run_dir else Path(args.run_root or PROJECT / 'runs') / args.run_id
            result = read_status(root, config)
        elif args.command == 'archive':
            from .pipeline import archive_run
            root = Path(args.run_dir) if args.run_dir else Path(args.run_root or PROJECT / 'runs') / args.run_id
            result = archive_run(root, config)
        elif args.command == 'smoke':
            from .smoke import synthetic_smoke
            result = synthetic_smoke(config,args.run_id,args.run_root)
        elif args.command == 'report':
            from .reports import write_reports
            if not args.run_dir: p.error('--run-dir is required')
            snapshot = Path(args.run_dir)/'config.json'
            if snapshot.is_file(): config = load_config(snapshot)
            result = write_reports(Path(args.run_dir),config)
            result = {'report':str(Path(args.run_dir).resolve()/'report.html'), 'missing_inputs':result['provenance']['missing_enabled_inputs']}
        else:
            from .review import export_review, summarize_review
            if args.command == 'review-export':
                if not args.run_dir: p.error('--run-dir is required')
                result = export_review(Path(args.run_dir))
            else:
                if not args.ratings: p.error('--ratings is required')
                result = summarize_review(args.ratings)
        if args.output: write_json(args.output,result)
        else: print(json.dumps(result,indent=2,allow_nan=False))
        return code
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        print(json.dumps({'error':str(exc)},indent=2),file=sys.stderr); return 2


if __name__ == '__main__': raise SystemExit(main())
