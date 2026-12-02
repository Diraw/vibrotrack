"""Batch gates: geometry.json is a product, not an optional extra.

The 2026-11-19 incident: index.json recorded ``geometry_sha256 = null`` for a
batch whose geometry had been dropped by curate, so accept and verify had
nothing to compare and the batch froze without a wall radius or a phi.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from vibrotrack import batch, case_output, cli, schema


def _write_case(batch_dir, name='syn', counts=(2, 1)):
    case = Path(batch_dir) / 'sequences' / name
    case.mkdir(parents=True)
    n = sum(counts)
    fields = {
        'xy_px': np.asarray([[10.0 + 20 * i, 10.0] for i in range(n)], np.float32),
        'radius_px': np.full(n, 5.0, np.float32),
        'theta_rad': np.full(n, 0.3, np.float32),
        'center_valid': np.ones(n, bool),
        'angle_valid': np.ones(n, bool),
        'confidence': np.full(n, 0.8, np.float32),
        'edge_rmse_px': np.full(n, 0.5, np.float32),
        'marker_offset_px': np.full(n, 11.0, np.float32),
        'marker_area_px': np.full(n, 210.0, np.float32),
        'neighbor_distance_px': np.full(n, 40.0, np.float32),
        'boundary_distance_px': np.full(n, 100.0, np.float32),
        'quality_bits': np.zeros(n, np.uint16),
        'segment_id': np.arange(n, dtype=np.int32),
        'previous_detection': np.full(n, -1, np.int64),
        'link_valid': np.zeros(n, bool),
        'step_px': np.full(n, np.nan, np.float32),
        'dtheta_rad': np.full(n, np.nan, np.float32),
        'frame_ids': np.arange(len(counts), dtype=np.int64),
        'frame_offsets': np.concatenate([[0], np.cumsum(counts)]).astype(np.int32),
        'schema_version': np.asarray('chunk/v1'),
    }
    np.savez(case / 'chunk_00000_00001.npz', **fields)
    (case / 'dataset.json').write_text(json.dumps({
        'schema_version': 'dataset/v1',
        'case': name,
        'n_frames': len(counts),
        'image': {'width': 60, 'height': 60, 'dtype': 'uint8'},
        'qc': {'status': 'extracted'},
        'outputs': [],
    }), encoding='utf8')
    (case / 'run_config.json').write_text(json.dumps({'case': name}), encoding='utf8')
    return case


def _write_geometry(case, wall=500.0):
    (case / 'geometry.json').write_text(json.dumps({
        'schema': 'geometry/v1',
        'case_id': case.name,
        'wall_radius_px': wall,
        'n_particles': 2,
        'phi': 0.02,
        'n_detected_median': 2.0,
    }), encoding='utf8')


def test_index_refuses_a_case_without_geometry(tmp_path):
    batch_dir = tmp_path / 'batch'
    _write_case(batch_dir)
    try:
        batch.build_index(batch_dir)
    except FileNotFoundError as exc:
        assert 'geometry.json' in str(exc)
    else:
        raise AssertionError('index accepted a case without geometry.json')
    assert not (batch_dir / 'index.json').exists()


def test_allow_missing_geometry_indexes_but_accept_refuses(tmp_path):
    batch_dir = tmp_path / 'batch'
    _write_case(batch_dir)
    index = batch.build_index(batch_dir, allow_missing_geometry=True)
    rec = index['sequences'][0]
    assert rec['geometry'] is None
    assert rec['geometry_warning']

    report = batch.accept(batch_dir)
    assert report['accepted'] is False
    problems = [p for r in report['sequences'] for p in r['problems']]
    assert any('geometry' in p for p in problems)


def test_index_hashes_the_geometry_bytes_it_parsed(tmp_path, monkeypatch):
    batch_dir = tmp_path / 'batch'
    case = _write_case(batch_dir)
    _write_geometry(case)
    geometry_path = case / 'geometry.json'
    original_hash = schema.sha256(geometry_path)
    loads = json.loads
    replaced = False

    def parse_then_replace_geometry(data, *args, **kwargs):
        nonlocal replaced
        result = loads(data, *args, **kwargs)
        if isinstance(result, dict) and result.get('schema') == 'geometry/v1' and not replaced:
            schema.write_json(geometry_path, dict(result, phi=0.04))
            replaced = True
        return result

    with monkeypatch.context() as patch:
        patch.setattr(json, 'loads', parse_then_replace_geometry)
        record, = batch.build_index(batch_dir)['sequences']

    assert replaced
    assert record['geometry']['phi'] == 0.02
    assert record['geometry_sha256'] == original_hash
    assert schema.read_json(geometry_path)['phi'] == 0.04
    report, _ = batch.verify(batch_dir)
    assert not report['accepted']
    assert 'geometry sha256' in report['sequences'][0]['problems'][0]


def test_geometry_hash_is_part_of_the_gate(tmp_path):
    batch_dir = tmp_path / 'batch'
    case = _write_case(batch_dir)
    _write_geometry(case)
    batch.build_index(batch_dir)
    assert batch.accept(batch_dir)['accepted'] is True
    report, bad = batch.verify(batch_dir)
    assert report['accepted'] is True and bad == []

    _write_geometry(case, wall=501.0)          # file changed after indexing
    report, _bad = batch.verify(batch_dir)
    assert report['accepted'] is False
    problems = [p for r in report['sequences'] for p in r['problems']]
    assert any('geometry sha256' in p for p in problems)


def test_archive_holds_publication_locks_during_copy(tmp_path, monkeypatch):
    batch_dir = tmp_path / 'batch'
    case = _write_case(batch_dir)
    _write_geometry(case)
    chunk = next(case.glob('chunk_*.npz'))
    manifest = schema.read_json(case / 'dataset.json')
    manifest['outputs'] = schema.outputs_record(case, [chunk.name])
    schema.write_json(case / 'dataset.json', manifest)
    batch.build_index(batch_dir)
    assert batch.accept(batch_dir)['accepted']
    copytree = batch.shutil.copytree

    def interleave_copy(src, dest, *args, **kwargs):
        if Path(src) == batch_dir:
            with pytest.raises(RuntimeError, match='another extraction or archive'):
                with case_output.case_lock(case):
                    pass
            _write_case(batch_dir, name='late')
        return copytree(src, dest, *args, **kwargs)

    monkeypatch.setattr(batch.shutil, 'copytree', interleave_copy)
    dest, frozen = batch.archive(batch_dir, tmp_path / 'archives')

    archived = dest / 'sequences' / case.name
    assert schema.read_json(archived / 'dataset.json')['outputs'][0]['sha256'] == (
        schema.sha256(archived / chunk.name))
    assert not (dest / 'sequences' / 'late').exists()
    assert not any(case_output.LOCK_NAME in record['path'] for record in frozen['files'])


@pytest.mark.parametrize('interrupted', [False, True])
def test_archive_force_preserves_old_copy_when_source_case_is_busy(tmp_path, interrupted):
    batch_dir = tmp_path / 'batch'
    case = _write_case(batch_dir)
    _write_geometry(case)
    batch.build_index(batch_dir)
    assert batch.accept(batch_dir)['accepted']
    archive_root = tmp_path / 'archives'
    previous = archive_root / batch_dir.name / 'FROZEN.json'
    schema.write_json(previous, {'generation': 'previous', 'archive_level': 'technical'})

    if interrupted:
        schema.write_json(case / case_output.STAGE_NAME / 'prepared.json', {})
        with pytest.raises(RuntimeError, match='publication interrupted'):
            batch.archive(batch_dir, archive_root, force=True)
    else:
        with case_output.case_lock(case):
            with pytest.raises(RuntimeError, match='another extraction or archive'):
                batch.archive(batch_dir, archive_root, force=True)
    assert schema.read_json(previous) == {'generation': 'previous', 'archive_level': 'technical'}


@pytest.mark.parametrize('interrupt_at', ['after_backup', 'before_install', 'after_install'])
def test_archive_force_restores_after_interrupted_rename(tmp_path, monkeypatch, interrupt_at):
    batch_dir = tmp_path / 'batch'
    _write_geometry(_write_case(batch_dir))
    batch.build_index(batch_dir)
    assert batch.accept(batch_dir)['accepted']
    archive_root = tmp_path / 'archives'
    dest = archive_root / batch_dir.name
    schema.write_json(dest / 'FROZEN.json', {'generation': 'previous', 'archive_level': 'technical'})
    (dest / 'old-product.txt').write_text('preserve me', encoding='utf8')
    rename = Path.rename

    def interrupt_rename(self, target):
        is_install = self.name == 'snapshot' and Path(target) == dest
        if interrupt_at == 'before_install' and is_install:
            raise KeyboardInterrupt
        result = rename(self, target)
        if ((interrupt_at == 'after_backup' and self == dest and Path(target).name == 'previous')
                or (interrupt_at == 'after_install' and is_install)):
            raise KeyboardInterrupt
        return result

    monkeypatch.setattr(Path, 'rename', interrupt_rename)
    with pytest.raises(KeyboardInterrupt):
        batch.archive(batch_dir, archive_root, force=True)

    assert schema.read_json(dest / 'FROZEN.json') == {'generation': 'previous', 'archive_level': 'technical'}
    assert (dest / 'old-product.txt').read_text(encoding='utf8') == 'preserve me'
    assert list(archive_root.iterdir()) == [dest]


def test_index_locks_case_from_manifest_read_through_sidecar_hash(tmp_path, monkeypatch):
    batch_dir = tmp_path / 'batch'
    case = _write_case(batch_dir)
    _write_geometry(case)
    manifest_path = case / 'dataset.json'
    config_path = case / 'run_config.json'
    old = schema.read_json(manifest_path)
    schema.write_json(manifest_path, dict(old, dataset_id='before'))
    read_json, sha256 = schema.read_json, schema.sha256
    attempted_publications = []

    def try_publish(stage):
        attempted_publications.append(stage)
        with pytest.raises(RuntimeError, match='another extraction or archive'):
            with case_output.case_lock(case):
                with case_output.stage_case(case) as incoming:
                    schema.write_json(incoming / 'dataset.json', dict(old, dataset_id='after'))

    def pause_after_manifest(path):
        result = read_json(path)
        if path == manifest_path:
            try_publish('manifest')
        return result

    def pause_at_last_hash(path):
        if path == config_path:
            try_publish('config hash')
        return sha256(path)

    monkeypatch.setattr(schema, 'read_json', pause_after_manifest)
    monkeypatch.setattr(schema, 'sha256', pause_at_last_hash)
    record, = batch.build_index(batch_dir)['sequences']
    assert attempted_publications == ['manifest', 'config hash']
    assert record['dataset_id'] == 'before'
    assert record['dataset_sha256'] == sha256(manifest_path)
    assert record['npz_sha256'] == sha256(case / record['npz_file'])


@pytest.mark.parametrize('force', [False, True])
def test_archive_rejects_late_reindex_and_accept_without_replacing_destination(tmp_path, monkeypatch, force):
    batch_dir = tmp_path / 'batch'
    case = _write_case(batch_dir)
    _write_geometry(case)
    batch.build_index(batch_dir)
    assert batch.accept(batch_dir)['accepted']

    # Prepare the metadata a concurrent index/accept had already generated.
    newer = tmp_path / 'newer'
    for name in (case.name, 'late'):
        _write_geometry(_write_case(newer, name=name))
    new_index = batch.build_index(newer)
    new_acceptance = batch.accept(newer)
    assert new_acceptance['accepted']
    archive_root = tmp_path / 'archives'
    previous = archive_root / batch_dir.name / 'FROZEN.json'
    if force:
        schema.write_json(previous, {'generation': 'previous', 'archive_level': 'technical'})
    copytree = batch.shutil.copytree

    def interleave_copy(src, dest, *args, **kwargs):
        if Path(src) == batch_dir:
            _write_geometry(_write_case(batch_dir, name='late'))
            schema.write_json(batch_dir / 'index.json', new_index)
            schema.write_json(batch_dir / 'acceptance.json', new_acceptance)
        return copytree(src, dest, *args, **kwargs)

    monkeypatch.setattr(batch.shutil, 'copytree', interleave_copy)
    with pytest.raises(ValueError, match='archive snapshot case set disagrees'):
        batch.archive(batch_dir, archive_root, force=force)
    if force:
        assert schema.read_json(previous) == {'generation': 'previous', 'archive_level': 'technical'}
    else:
        assert not previous.parent.exists()
    assert not list(archive_root.glob('.vibrotrack-archive-*'))


@pytest.mark.parametrize('historical_mix', [False, True])
def test_archive_rejects_stale_or_mixed_index(tmp_path, historical_mix):
    batch_dir = tmp_path / 'batch'
    case = _write_case(batch_dir)
    _write_geometry(case)
    manifest = case / 'dataset.json'
    schema.write_json(manifest, dict(schema.read_json(manifest), dataset_id='old'))
    index = batch.build_index(batch_dir)
    assert batch.accept(batch_dir)['accepted']
    diagnostic = 'hash disagrees'
    if historical_mix:
        schema.write_json(manifest, dict(schema.read_json(manifest), dataset_id='new'))
        index['sequences'][0]['dataset_sha256'] = schema.sha256(manifest)
        schema.write_json(batch_dir / 'index.json', index)
        # Older acceptance reports did not record the index hash.
        report = schema.read_json(batch_dir / 'acceptance.json')
        del report['index_sha256']
        schema.write_json(batch_dir / 'acceptance.json', report)
        diagnostic = 'dataset ID disagrees'
    else:
        # Keep the ID stable so only the stale hash catches the old index.
        schema.write_json(manifest, dict(schema.read_json(manifest), changed=True))

    with pytest.raises(ValueError, match=diagnostic):
        batch.archive(batch_dir, tmp_path / 'archives', force=True)


def test_archive_force_still_requires_index_and_acceptance(tmp_path):
    batch_dir = tmp_path / 'batch'
    _write_case(batch_dir)
    archive_root = tmp_path / 'archives'
    with pytest.raises(FileNotFoundError, match='accept'):
        batch.archive(batch_dir, archive_root, force=True)
    assert not (archive_root / batch_dir.name).exists()


def test_archive_requires_acceptance_for_exact_index_bytes(tmp_path):
    batch_dir = tmp_path / 'batch'
    _write_geometry(_write_case(batch_dir))
    index = batch.build_index(batch_dir)
    report = batch.accept(batch_dir, min_angle=0.5)
    assert report['accepted']
    assert report['index_sha256'] == schema.sha256(batch_dir / 'index.json')
    index['created_at'] = '2026-11-19T00:00:00+00:00'
    schema.write_json(batch_dir / 'index.json', index)
    archive_root = tmp_path / 'archives'
    with pytest.raises(ValueError, match='index hash disagrees with acceptance.json'):
        batch.archive(batch_dir, archive_root)

    # Legacy reports remain valid when their case set and all product hashes agree.
    del report['index_sha256']
    schema.write_json(batch_dir / 'acceptance.json', report)
    dest, _ = batch.archive(batch_dir, archive_root)
    assert schema.read_json(dest / 'acceptance.json') == report


def test_archive_refuses_destination_that_contains_the_source(tmp_path):
    batch_dir = tmp_path / 'batch' / 'batch'
    case = _write_case(batch_dir)
    with pytest.raises(ValueError, match='outside the source'):
        batch.archive(batch_dir, tmp_path, force=True)
    assert (case / 'dataset.json').is_file()


def test_archive_rejects_stale_verification_and_does_not_publish(tmp_path):
    source = tmp_path / 'batch'
    seq = _write_case(source)
    _write_geometry(seq)
    batch.build_index(source)
    assert batch.accept(source)['accepted']
    _write_geometry(seq, wall=501.)
    store = tmp_path / 'store'
    with pytest.raises(ValueError, match='hash disagrees'):
        batch.archive(source, store)
    assert not (store / source.name).exists()


def test_verify_rejects_case_added_after_indexing(tmp_path):
    source = tmp_path / 'batch'
    _write_geometry(_write_case(source))
    batch.build_index(source)
    assert batch.accept(source)['accepted']
    _write_geometry(_write_case(source, name='unindexed'))
    with pytest.raises(ValueError, match='sequence list does not match'):
        batch.verify(source)


def test_technical_freeze_readback_and_technical_replacement(tmp_path):
    source = tmp_path / 'batch'
    _write_geometry(_write_case(source))
    batch.build_index(source)
    assert batch.accept(source)['accepted']
    store = tmp_path / 'archive'
    dest, frozen = batch.archive(source, store)
    assert frozen['archive_level'] == 'technical'
    files = {p.relative_to(dest): p.read_bytes() for p in dest.rglob('*') if p.is_file()}
    receipt = tmp_path / 'readback.json'
    assert cli.main(['verify', '--batch-dir', str(dest), '--receipt', str(receipt)]) == 0
    assert schema.read_json(receipt)['frozen_sha256'] == schema.sha256(dest / 'FROZEN.json')
    assert files == {p.relative_to(dest): p.read_bytes() for p in dest.rglob('*') if p.is_file()}
    with pytest.raises(ValueError, match='read-only'):
        batch.accept(dest)
    with pytest.raises(ValueError, match='outside'):
        cli.main(['verify', '--batch-dir', str(dest), '--receipt', str(dest / 'readback.json')])
    (dest / 'uncatalogued.txt').touch()
    with pytest.raises(ValueError, match='mismatch'):
        batch.verify_frozen(dest)
    old_manifest = (dest / 'FROZEN.json').read_bytes()
    # Restore the fixture before checking that a technical replacement keeps it.
    (dest / 'uncatalogued.txt').unlink()
    batch.archive(source, store, force=True)
    backup, = store.glob('.batch.backup-*')
    assert (backup / 'FROZEN.json').read_bytes() == old_manifest


def test_failed_replacement_restores_the_old_archive(tmp_path, monkeypatch):
    source = tmp_path / 'batch'
    _write_geometry(_write_case(source))
    batch.build_index(source)
    assert batch.accept(source)['accepted']
    store = tmp_path / 'archive'
    dest, _ = batch.archive(source, store)
    old = schema.sha256(dest / 'FROZEN.json')
    rename = Path.rename

    def fail_publish(path, target):
        if path.name == 'snapshot' and Path(target) == dest:
            raise OSError('simulated publish failure')
        return rename(path, target)

    monkeypatch.setattr(Path, 'rename', fail_publish)
    with pytest.raises(OSError, match='simulated publish failure'):
        batch.archive(source, store, force=True)
    assert batch.verify_frozen(dest)['frozen_sha256'] == old


def test_tracking_archive_requires_bound_approval_and_motion_limit(tmp_path):
    source = tmp_path / 'batch'
    seq = _write_case(source, counts=(2, 2))
    _write_geometry(seq)
    npz, = seq.glob('chunk_*.npz')
    with np.load(npz) as z:
        columns = dict(z)
    columns.update(xy_px=np.array([[10, 10], [28, 10], [12, 10], [27, 10]], np.float32),
                   segment_id=np.array([0, 1, 0, 1]), previous_detection=np.array([-1, -1, 0, 1]),
                   link_valid=np.array([False, False, True, True]), step_px=np.array([np.nan, np.nan, 2., 1.]))
    np.savez(npz, **columns)
    ds = seq / 'dataset.json'
    dataset = schema.read_json(ds)
    dataset['retention'] = {'raw_path': 'test-raw'}
    schema.write_json(ds, dataset)
    batch.build_index(source)
    assert batch.accept(source)['accepted']

    inventory = source / 'inventory.json'
    schema.write_json(inventory, {'cases': [{'case': 'syn', 'frames': 2, 'raw': 'test-raw'}]})
    evidence = source / 'confirmation.txt'
    evidence.write_text('Operator accepted the full two-frame run with a 2.5 px limit.', encoding='utf8')
    manifest = source / 'archive-review.json'
    schema.write_json(manifest, {'schema': 'vibrotrack/archive-review/v1',
        'source_inventory': {'path': inventory.name, 'sha256': schema.sha256(inventory)},
        'cases': [{'case': 'syn', 'expected_n': 2, 'expected_frames': 2, 'review_record': 'review-record.json'}]})
    record = source / 'review-record.json'
    approval = {'case': 'syn', 'operator': 'fixtures', 'confirmed': True,
                'scope': 'full_duration_particle_centres_and_temporal_tracks', 'frame_range': [0, 1],
                'source_chunks': {npz.name: schema.sha256(npz)}, 'max_step_px': 1.5,
                'approval_ref': evidence.name, 'approval_ref_sha256': schema.sha256(evidence)}
    data = {'schema': 'vibrotrack/review-record/v1', 'events': [], 'approval': approval}
    schema.write_json(record, data)
    target = tmp_path / 'archive'
    with pytest.raises(ValueError, match='displacement'):
        batch.archive(source, target, level='tracking', review_manifest=manifest)
    approval['max_step_px'] = 2.5
    schema.write_json(record, data)
    with pytest.raises(ValueError, match='required scope'):
        batch.archive(source, target, level='truth', review_manifest=manifest)
    approval['approval_ref_sha256'] = 'wrong'
    schema.write_json(record, data)
    with pytest.raises(ValueError, match='evidence hash'):
        batch.archive(source, target, level='tracking', review_manifest=manifest)
    approval['approval_ref_sha256'] = schema.sha256(evidence)
    schema.write_json(record, data)
    dest, frozen = batch.archive(source, target, level='tracking', review_manifest=manifest)
    assert frozen['archive_level'] == 'tracking'
    assert schema.read_json(dest / 'archive_acceptance.json')['cases'][0]['motion']['largest_step']['step_px'] == 2.0
    assert batch.verify_frozen(dest)['archive_level'] == 'tracking'
