"""Tests for the optional review/curation layer (no detector calls)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from vibrotrack import cli
from vibrotrack import review


def _make_case(tmp_path):
    case = tmp_path / 'case'
    case.mkdir()
    # Frame 0 has two detections, frame 1 has one: frame 1 is the anomaly.
    fields = {
        'xy_px': np.array([[10, 10], [30, 10], [10, 30]], np.float32),
        'radius_px': np.array([5, 5, 5], np.float32),
        'theta_rad': np.array([0.0, np.nan, 0.5], np.float32),
        'center_valid': np.array([True, True, True]),
        'angle_valid': np.array([True, False, True]),
        'confidence': np.array([0.9, 0.8, 0.7], np.float32),
        'segment_id': np.array([0, 1, 0], np.int32),
        'frame_ids': np.array([0, 1], np.int64),
        'frame_offsets': np.array([0, 2, 3], np.int32),
        'schema_version': np.array('chunk/v1'),
        'wall_model': np.array('off'),
    }
    np.savez(case / 'chunk_00000_00001.npz', **fields)
    (case / 'dataset.json').write_text(json.dumps({
        'schema_version': 'dataset/v1',
        'image': {'width': 60, 'height': 60, 'dtype': 'uint8'},
        'outputs': [],
        'qc': {'status': 'extracted'},
    }, indent=2), encoding='utf8')
    return case


def test_queue_flags_count_mismatch_and_is_json_serialisable(tmp_path):
    case = _make_case(tmp_path)
    queue, selected = review.build_queue(case)
    assert queue['schema'] == 'review-queue/v1'
    assert queue['expected_count'] == 2
    assert [f['frame'] for f in queue['frames']] == [1]
    assert queue['frames'][0]['delta'] == -1
    assert len(selected[1]['xy_px']) == 1
    json.dumps(queue)


def test_curate_add_remove_is_separate_and_marks_manual(tmp_path):
    case = _make_case(tmp_path)
    actions = tmp_path / 'actions.json'
    actions.write_text(json.dumps({
        'schema': 'review-actions/v1',
        'case': 'case',
        'actions': [
            {'frame': 0, 'op': 'remove', 'xy_px': [10, 10]},
            {'frame': 1, 'op': 'add', 'xy_px': [25, 25], 'radius_px': 5},
        ],
    }), encoding='utf8')
    out = tmp_path / 'curated'
    original = (case / 'chunk_00000_00001.npz').read_bytes()
    rec = review.apply_actions(case, actions, out, tolerance=2.0)
    assert rec['n_applied'] == 2
    assert rec['n_skipped'] == 0
    assert (case / 'chunk_00000_00001.npz').read_bytes() == original
    with np.load(out / 'sequences' / 'case' / 'chunk_00000_00001.npz',
                 allow_pickle=False) as z:
        counts = np.diff(z['frame_offsets']).tolist()
        assert counts == [1, 2]
        assert int(z['manual_edit'].sum()) == 1
        manual = np.where(z['manual_edit'] == 1)[0][0]
        assert z['segment_id'][manual] == -1
        assert bool(z['angle_valid'][manual]) is False
        assert z['xy_px'][manual].tolist() == [25.0, 25.0]
    assert (out / 'review.json').exists()
    ds = json.loads((out / 'sequences' / 'case' / 'dataset.json').read_text(encoding='utf8'))
    assert ds['qc']['status'] == 'curated'


def test_curate_preserves_provenance_of_retained_rows(tmp_path):
    case = _make_case(tmp_path)
    chunk = case / 'chunk_00000_00001.npz'
    with np.load(chunk, allow_pickle=False) as source:
        fields = dict(source)
    fields['manual_edit'] = np.array([1, 0, 0], np.uint8)
    fields['recovered'] = np.array([0, 0, 1], np.uint8)
    np.savez(chunk, **fields)

    actions = tmp_path / 'second_review.json'
    review.write_json(actions, {
        'schema': 'review-actions/v1', 'case': case.name,
        'actions': [
            {'frame': 0, 'op': 'remove', 'xy_px': [30, 10]},
            {'frame': 1, 'op': 'add', 'xy_px': [25, 25], 'radius_px': 5},
        ],
    })
    out = tmp_path / 'second_curation'
    review.apply_actions(case, actions, out, tolerance=2)
    with np.load(out / 'sequences' / case.name / chunk.name, allow_pickle=False) as result:
        assert result['manual_edit'].tolist() == [1, 0, 1]
        assert result['recovered'].tolist() == [0, 1, 0]


def test_review_cli_writes_queue_and_frame(tmp_path):
    raw = tmp_path / 'raw'
    raw.mkdir()
    Image.fromarray(np.full((60, 60), 20, np.uint8)).save(raw / 'frame_0000.tiff')
    Image.fromarray(np.full((60, 60), 20, np.uint8)).save(raw / 'frame_0001.tiff')
    cfg = tmp_path / 'apparatus.yaml'
    cfg.write_text(yaml.safe_dump({
        'apparatus': 'test', 'fps': 10.0, 'px_per_mm': 1.0,
        'particle': {'diameter_mm': 1.0},
        'image': {'width': 60, 'height': 60, 'dtype': 'uint8'},
        'scale_levels': [0, 255],
    }, sort_keys=False), encoding='utf8')
    case = _make_case(tmp_path)
    out = tmp_path / 'review'
    assert cli.main(['review', '--raw', str(raw), '--case-dir', str(case),
                     '--config', str(cfg), '--out', str(out)]) == 0
    q = json.loads((out / 'review_queue.json').read_text(encoding='utf8'))
    assert q['frames'][0]['frame'] == 1
    assert (out / q['frames'][0]['image']).exists()


def test_curate_cli(tmp_path):
    case = _make_case(tmp_path)
    actions = tmp_path / 'actions.json'
    actions.write_text(json.dumps({
        'schema': 'review-actions/v1',
        'actions': [{'frame': 1, 'op': 'add', 'xy_px': [20, 20]}],
    }), encoding='utf8')
    out = tmp_path / 'curated'
    assert cli.main(['curate', '--case-dir', str(case), '--actions', str(actions),
                     '--out', str(out), '--tolerance', '2']) == 0
    assert (out / 'review.json').exists()


def test_curate_can_estimate_manual_orientation(tmp_path):
    case = _make_case(tmp_path)
    image = np.full((60, 60), 25, np.uint8)
    yy, xx = np.mgrid[:60, :60]
    image[(xx - 30) ** 2 + (yy - 30) ** 2 <= 23 ** 2] = 185
    image[(xx - 30) ** 2 + (yy - 21) ** 2 <= 6 ** 2] = 35
    actions = tmp_path / 'actions.json'
    actions.write_text(json.dumps({
        'schema': 'review-actions/v1',
        'actions': [{'frame': 1, 'op': 'add', 'xy_px': [30, 30], 'radius_px': 5}],
    }), encoding='utf8')
    out = tmp_path / 'curated'
    review.apply_actions(case, actions, out, tolerance=2.0,
                         image_loader=lambda _frame: image)
    with np.load(out / 'sequences' / 'case' / 'chunk_00000_00001.npz',
                 allow_pickle=False) as z:
        manual = np.where(z['manual_edit'] == 1)[0]
        assert len(manual) == 1
        i = int(manual[0])
        assert bool(z['angle_valid'][i]) is True
        assert abs(float(z['theta_rad'][i]) - np.pi / 2) < 0.25


def test_queue_hints_point_at_the_missing_particle(tmp_path):
    case = _make_case(tmp_path)
    queue, _ = review.build_queue(case)
    hints = queue['frames'][0]['hints']
    assert len(hints) == 1
    assert hints[0]['segments'] == [1]
    assert hints[0]['xy_px'] == [30.0, 10.0]
    assert hints[0]['distance'] == 1


def test_curate_carries_geometry_and_refreshes_its_detection_median(tmp_path):
    """A curated copy must stay a complete case.

    geometry.json went missing from every curated batch on 2026-11-19 because
    this pass copied only dataset.json and run_config.json; the container
    geometry is inherited, so it has to travel with the rows while its
    detection median follows the new chunks.
    """
    case = _make_case(tmp_path)
    (case / 'geometry.json').write_text(json.dumps({
        'schema': 'geometry/v1', 'case_id': 'case', 'wall_radius_px': 500.0,
        'n_particles': 2, 'phi': 0.02, 'n_detected_median': 99.0,
    }), encoding='utf8')
    (case / 'full_summary.json').write_text(
        json.dumps({'case': 'case', 'segments': 2}), encoding='utf8')
    actions = tmp_path / 'actions.json'
    actions.write_text(json.dumps({
        'schema': 'review-actions/v1',
        'actions': [{'frame': 0, 'op': 'remove', 'xy_px': [10, 10]}],
    }), encoding='utf8')

    out_case = tmp_path / 'curated' / 'sequences' / 'case'
    review.apply_actions(case, actions, tmp_path / 'curated', tolerance=2.0)

    geo = json.loads((out_case / 'geometry.json').read_text(encoding='utf8'))
    assert geo['wall_radius_px'] == 500.0
    assert geo['phi'] == 0.02
    assert geo['n_detected_median'] == 1.0      # frame counts are now 1 and 1
    assert (out_case / 'dataset.json').exists()
    assert (out_case / 'review.json').exists()
    # The parent summaries describe the parent's linked product; curation
    # invalidates the linking, so they must not travel.
    assert not (out_case / 'full_summary.json').exists()
