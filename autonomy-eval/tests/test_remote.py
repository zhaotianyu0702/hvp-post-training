import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from autonomy_eval.remote import build_sbatch, build_submission, validate_remote_config
from autonomy_eval.o2_worker import check_compute_node, check_model_paths, server_command, expected_aliases, wait_ready, check_run_preflight, evaluation_command


def config():
    return {'remote': {'ssh_host': 'user@o2.example', 'workspace': '/remote/work space', 'python': '/remote/bin/python', 'env_file': None}, 'slurm': {'partition': 'gpu', 'account': 'example', 'gres': 'gpu:1', 'cpus': 8, 'mem': '64G', 'time': '04:00:00'}, 'serving': {'base_model_path': '/models/base', 'base_model_id': 'Qwen/example', 'base_model_revision': 'abc', 'tokenizer_path': '/models/base', 'port': 8000, 'max_model_len': 8192, 'max_lora_rank': 64, 'vllm_version': '0.10.0'}, 'adapters': {'autonomy_sft': '/models/a', 'joint_sft': '/models/b'}}

class RemoteTests(unittest.TestCase):
    def test_preflight_missing_and_invalid(self):
        c = config(); c['remote']['ssh_host'] = None; c['slurm']['account'] = 'ok\n#SBATCH --exclusive'
        issues = validate_remote_config(c)
        self.assertTrue(any('ssh_host' in x for x in issues)); self.assertTrue(any('slurm.account' in x for x in issues))
        self.assertEqual(build_submission(c, Path('.'))['commands'], [])
        with self.assertRaises(ValueError): build_sbatch(c, '/remote/config.json')
    def test_quote_paths_and_no_secret(self):
        c = config(); c['remote']['workspace'] = "/remote/a'; touch /tmp/pwn; '"
        result = build_submission(c, Path('.'))
        self.assertEqual(result['issues'], []); self.assertIn("'\"'\"'", result['sbatch'])
        self.assertIn("--exclude='.env'", result['commands'][1]); self.assertNotIn('source ', result['sbatch'])
    def test_loopback_and_aliases(self):
        cmd = server_command(config())
        self.assertEqual(cmd[cmd.index('--host') + 1], '127.0.0.1')
        self.assertIn('base', cmd); self.assertIn('autonomy_sft=/models/a', cmd); self.assertIn('joint_sft=/models/b', cmd)
    def test_optional_account_and_adapters(self):
        c = config(); c['slurm']['account'] = None; c['adapters'].update({'dpo': '/models/dpo', 'grpo': None})
        self.assertEqual(validate_remote_config(c), [])
        self.assertNotIn('--account=', build_sbatch(c, '/remote/config.json'))
        self.assertIn('dpo=/models/dpo', server_command(c))
        command = server_command(c)
        self.assertEqual(command[command.index('--max-loras') + 1], '3')
        self.assertEqual(command[command.index('--generation-config') + 1], 'vllm')
        c['slurm']['constraint'] = 'a100'
        self.assertIn('#SBATCH --constraint=a100', build_sbatch(c, '/remote/config.json'))
        self.assertEqual(expected_aliases(c), ('base', 'autonomy_sft', 'joint_sft', 'dpo'))
        c['adapters']['bad alias'] = '/models/bad'
        self.assertTrue(any('alias' in issue for issue in validate_remote_config(c)))
    @patch('autonomy_eval.o2_worker.importlib.metadata.version', return_value='0.10.0')
    def test_base_id_matches_optional_adapter(self, _):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); base = root / 'base'; base.mkdir(); (base / 'config.json').write_text('{}')
            c = config(); c['serving']['base_model_path'] = c['serving']['tokenizer_path'] = str(base)
            c['adapters']['dpo'] = str(root / 'dpo')
            for name in c['adapters']:
                p = root / name; p.mkdir(); (p / 'adapter_config.json').write_text(json.dumps({'base_model_name_or_path': 'Qwen/example'})); c['adapters'][name] = str(p)
            check_model_paths(c)
            (root / 'dpo' / 'adapter_config.json').write_text(json.dumps({'base_model_name_or_path': 'wrong'}))
            with self.assertRaisesRegex(RuntimeError, 'dpo adapter base'): check_model_paths(c)
    def test_readiness_requires_optional_alias(self):
        import io
        from unittest.mock import Mock
        process = Mock(); process.poll.return_value = None
        data = json.dumps({'data': [{'id': x} for x in ('base', 'autonomy_sft', 'joint_sft')]}).encode()
        with patch('autonomy_eval.o2_worker.urllib.request.urlopen', return_value=io.BytesIO(data)), patch('autonomy_eval.o2_worker.time.sleep'):
            with self.assertRaisesRegex(RuntimeError, 'timed out'):
                wait_ready(process, 8000, ('base', 'autonomy_sft', 'joint_sft', 'dpo'), timeout=0.01)
    def test_worker_resume_forwarding(self):
        self.assertEqual(evaluation_command('/config', 'final-001', True)[-3:], ['--run-id', 'final-001', '--resume'])
        self.assertNotIn('--resume', evaluation_command('/config', 'final-001'))

    def test_sbatch_resume_and_default_forwarding(self):
        import os
        import subprocess
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); (root / 'autonomy-eval').mkdir()
            fake_python = root / 'fake-python'
            fake_python.write_text('#!/bin/bash\nprintf "%s\\n" "$@" > "$CAPTURE_ARGS"\n')
            fake_python.chmod(0o755)
            c = config(); c['remote']['workspace'] = str(root); c['remote']['python'] = str(fake_python)
            script = root / 'job.sh'; script.write_text(build_sbatch(c, '/remote/config.json'))
            subprocess.run(['bash', '-n', str(script)], check=True)
            capture = root / 'args'; env = dict(os.environ, SLURM_JOB_ID='123', CAPTURE_ARGS=str(capture))
            env.pop('AUTONOMY_RESUME', None); env.pop('AUTONOMY_RUN_ID', None)
            subprocess.run(['bash', str(script)], env=env, check=True)
            args = capture.read_text().splitlines(); self.assertEqual(args[-1], 'o2-123'); self.assertNotIn('--resume', args)
            env.update(AUTONOMY_RUN_ID='final-001; touch injected', AUTONOMY_RESUME='1')
            subprocess.run(['bash', str(script)], env=env, check=True)
            args = capture.read_text().splitlines(); self.assertEqual(args[-2:], ['final-001; touch injected', '--resume'])
            self.assertFalse((root / 'autonomy-eval' / 'injected').exists())
    @patch('autonomy_eval.config.doctor')
    @patch('autonomy_eval.config.load_config')
    def test_preflight_reports_fields_before_launch(self, load, doctor):
        load.return_value = {'loaded': True}
        doctor.return_value = {'ready': False, 'issues': [{'field': 'data.training_manifest', 'message': 'required'}, {'field': 'remote.env_file', 'message': 'judge key required'}]}
        with self.assertRaisesRegex(RuntimeError, 'data.training_manifest: required; remote.env_file: judge key required'):
            check_run_preflight('/remote/config.json')
        doctor.assert_called_once_with({'loaded': True}, remote=True)
    @patch('autonomy_eval.o2_worker.platform.system', return_value='Darwin')
    def test_reject_mac(self, _):
        with self.assertRaisesRegex(RuntimeError, 'Mac'): check_compute_node({'SLURM_JOB_ID': '1', 'SLURMD_NODENAME': 'node'})
    @patch('autonomy_eval.o2_worker.platform.system', return_value='Linux')
    def test_reject_non_slurm(self, _):
        with self.assertRaisesRegex(RuntimeError, 'Slurm'): check_compute_node({})
    @patch('autonomy_eval.o2_worker.importlib.metadata.version', return_value='0.10.0')
    def test_adapter_base_mismatch(self, _):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); base = root / 'base'; base.mkdir(); (base / 'config.json').write_text('{}')
            c = config(); c['serving']['base_model_path'] = c['serving']['tokenizer_path'] = str(base)
            for name in ('autonomy_sft', 'joint_sft'):
                p = root / name; p.mkdir(); (p / 'adapter_config.json').write_text(json.dumps({'base_model_name_or_path': '/different'})); c['adapters'][name] = str(p)
            with self.assertRaisesRegex(RuntimeError, 'does not match'): check_model_paths(c)

if __name__ == '__main__': unittest.main()

def test_base_only_server_has_no_lora_flags():
    c = config(); c['adapters'] = {'autonomy_sft': None, 'joint_sft': None}
    assert validate_remote_config(c) == []
    assert '--enable-lora' not in server_command(c)
