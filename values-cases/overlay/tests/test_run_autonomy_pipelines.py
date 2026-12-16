import argparse
import json
from pathlib import Path

import pytest
from scripts import run_autonomy_pipelines as driver


def args(tmp_path, **kw):
    d = dict(pipeline='both', input=driver.source.INPUT, run_root=tmp_path / 'run', source_run_dir=None,
             snapshot=None, workers=2, resume=False, dry_run=False)
    d.update(kw)
    return argparse.Namespace(**d)


def test_dry_run_has_no_writes_or_calls(tmp_path, monkeypatch):
    missing = tmp_path / 'missing-source'
    for module, attr in ((driver.source, 'run'), (driver.control, 'build'), (driver.quality, 'run')):
        monkeypatch.setattr(module, attr, lambda *a, **k: pytest.fail('called during dry-run'))
    result = driver.run(args(tmp_path, source_run_dir=missing, dry_run=True))
    assert result['source_action'] == 'review' and result['a_action'] == 'derive'
    assert not missing.exists() and not (tmp_path / 'run').exists()


def test_a_only_reuses_valid_source_without_b(tmp_path, monkeypatch):
    monkeypatch.setattr(driver.quality, 'run', lambda *a, **k: pytest.fail('B must not run'))
    calls = []
    monkeypatch.setattr(driver.control, 'build', lambda input_path, source_dir, a_dir: calls.append((input_path, source_dir, a_dir)))
    monkeypatch.setattr(driver.quality, 'load_frozen_a', lambda *a: calls.append(('checked', driver.quality.HISTORICAL)))
    result = driver.run(args(tmp_path, pipeline='a'))
    assert result['source_action'] == 'reuse' and result['b_action'] == 'skip'
    assert calls[0][1] == driver.control.HISTORICAL
    assert calls[1] == ('checked', driver.control.HISTORICAL)


def test_source_configuration_and_b_stage(tmp_path, monkeypatch):
    source_dir = tmp_path / 'custom'
    source_dir.mkdir()
    (source_dir / 'manifest.json').write_text('{}')
    calls = []
    monkeypatch.setattr(driver.control, 'historical_reviews', lambda rows, inp, src: calls.append(('source', src)))
    monkeypatch.setattr(driver.control, 'build', lambda inp, src, a: calls.append(('build', src)))
    monkeypatch.setattr(driver.quality, 'load_frozen_a', lambda rows, inp, a: calls.append(('validate', driver.quality.HISTORICAL)))
    monkeypatch.setattr(driver.quality, 'run', lambda a: calls.append(('b', driver.quality.HISTORICAL)) or {'failed_count': 0})
    driver.run(args(tmp_path, pipeline='b', source_run_dir=source_dir))
    assert calls == [('source', source_dir), ('build', source_dir), ('validate', source_dir), ('b', source_dir)]


def test_snapshot_is_optional_export_metadata(tmp_path):
    snapshot = tmp_path / 'sheet-snapshot.json'
    result = driver.run(args(tmp_path, snapshot=snapshot, dry_run=True))
    assert result['snapshot'] == str(snapshot)
    assert not snapshot.exists() and not (tmp_path / 'run').exists()
