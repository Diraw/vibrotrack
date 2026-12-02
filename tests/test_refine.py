"""Tests for the local recovery pass (2026-11-12).

Each test pins one decision behind `vibrotrack refine`:
  * a hole in a track is found from the linked ids alone,
  * a fixed-radius fit seeded 7 px away converges to the true centre,
  * a fit that cannot pass the gates is refused instead of invented,
  * `refine_case` writes new rows, marks them recovered=1 and re-links the case.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from vibrotrack import refine as RF
from vibrotrack import relink as RL
from vibrotrack.cli import main

R = 37.0


def _frame(centers, size=700, seed=3, noise=6.0):
    rng = np.random.default_rng(seed)
    im = np.full((size, size), 45, np.float32)
    for x, y in centers:
        cv2.circle(im, (int(round(x)), int(round(y))), int(R), 220, -1)
        cv2.line(im, (int(round(x)), int(round(y))),
                 (int(round(x + 0.75 * R)), int(round(y - 0.5 * R))), 90, 5)
    im += rng.normal(0, noise, im.shape)
    return np.clip(im, 0, 255).astype(np.uint8)


def _frames(ids_and_rows):
    """Build the [(fid, record), ...] list used by relink._read_case."""
    out = []
    for fid, rows in ids_and_rows:
        xy = np.asarray([r[0] for r in rows], np.float32).reshape(-1, 2)
        rec = {
            'xy_px': xy,
            'radius_px': np.full(len(xy), R, np.float32),
            'theta_rad': np.full(len(xy), np.nan, np.float32),
            'angle_valid': np.zeros(len(xy), bool),
            'center_valid': np.ones(len(xy), bool),
            'confidence': np.full(len(xy), 0.8, np.float32),
            'edge_rmse_px': np.full(len(xy), 0.8, np.float32),
            'marker_offset_px': np.full(len(xy), np.nan, np.float32),
            'marker_area_px': np.zeros(len(xy), np.int16),
            'neighbor_distance_px': np.full(len(xy), 100.0, np.float32),
            'boundary_distance_px': np.full(len(xy), 200.0, np.float32),
            'quality_bits': np.zeros(len(xy), np.uint16),
            'outside_mask': np.zeros(len(xy), np.uint8),
            'manual_edit': np.zeros(len(xy), np.uint8),
            'segment_id': np.asarray([r[1] for r in rows], np.int32),
            'previous_detection': np.full(len(xy), -1, np.int64),
            'link_valid': np.zeros(len(xy), bool),
            'gap_frames': np.zeros(len(xy), np.int16),
            'link_margin_px': np.full(len(xy), np.nan, np.float32),
            'step_px': np.full(len(xy), np.nan, np.float32),
            'dtheta_rad': np.full(len(xy), np.nan, np.float32),
        }
        out.append((fid, rec))
    return out


def test_find_gaps_reads_holes_from_ids():
    frames = _frames([
        (10, [((100, 100), 7)]),
        (11, [((104, 101), 7)]),
        (13, [((112, 103), 7)]),      # hole at 12
        (14, [((116, 104), 7)]),
    ])
    gaps = RF.find_gaps(frames, max_gap=5)
    assert len(gaps) == 1
    g = gaps[0]
    assert g['track'] == 7 and g['f_lo'] == 11 and g['f_hi'] == 13
    assert g['frames'] == [12]
    pred = RF.predict(g, 12)
    assert np.allclose(pred, [108.0, 102.0])


def test_find_gaps_ignores_long_holes_and_unlinked_rows():
    frames = _frames([
        (10, [((100, 100), 7)]),
        (20, [((100, 100), 7)]),      # 10 frames: beyond max_gap
        (21, [((100, 100), -1)]),     # unlinked row
    ])
    assert RF.find_gaps(frames, max_gap=5) == []


def test_fit_local_converges_from_an_offset_seed():
    true = (350.0, 300.0)
    neighbour = (350.0 + 2 * R - 4, 300.0)     # hard-disc contact
    im = _frame([true, neighbour])
    fit = RF.fit_local(im, (true[0] + 7.0, true[1] - 2.0), R)
    assert fit is not None
    d = np.hypot(fit['xy_px'][0] - true[0], fit['xy_px'][1] - true[1])
    assert d < 2.0, d
    assert fit['rays'] >= 20
    assert fit['rmse'] <= 1.2


@pytest.mark.parametrize('rows, expected', [
    ([(0, [((100, 100), 0), ((400, 100), 1)]),
      (1, [((106, 100), 0), ((406, 100), 1)]),
      (2, [((112, 100), 0)]), (3, [((118, 100), 0)])], [2, 3]),
    ([(0, [((100, 100), 0)]), (1, [((106, 100), 0)]),
      (2, []), (3, [])], [2, 3]),
])
def test_find_gaps_tail_uses_case_end_including_empty_frames(rows, expected):
    gaps = RF.find_gaps(_frames(rows))
    assert sorted(f for g in gaps if g['kind'] == 'tail'
                  for f in g['frames']) == expected


def test_fit_local_refuses_an_empty_patch():
    im = np.full((400, 400), 45, np.uint8)
    assert RF.fit_local(im, (200.0, 200.0), R) is None


def test_refine_case_end_to_end(tmp_path):
    raw = tmp_path / 'raw'
    raw.mkdir()
    tracks = {
        0: [(120, 120), (126, 122), (138, 126), (144, 128)],
        1: [(400, 120), (406, 122), (412, 124), (418, 126)],
    }
    for fid in range(4):
        centers = [tracks[0][fid], tracks[1][fid]]
        im = _frame(centers)
        assert cv2.imwrite(str(raw / ('f_%04d.png' % fid)), im)

    case = tmp_path / 'in' / 'sequences' / 'demo'
    case.mkdir(parents=True)
    rows = []
    for fid in range(4):
        r = []
        for tid in (0, 1):
            if fid == 2 and tid == 0:
                continue                      # the hole to recover
            r.append((tracks[tid][fid], tid))
        rows.append((fid, r))
    frames = _frames(rows)
    ids = np.asarray([f for f, _ in frames], np.int64)
    counts = [len(rec['xy_px']) for _, rec in frames]
    arrays = {'frame_ids': ids,
              'frame_offsets': np.concatenate([[0], np.cumsum(counts)]).astype(np.int32)}
    keys = [k for k in frames[0][1]]
    for k in keys:
        arrays[k] = np.concatenate([rec[k] for _, rec in frames])
    arrays['schema_version'] = np.asarray('chunk/v1')
    np.savez_compressed(case / 'chunk_00000_0003.npz', **arrays)
    (case / 'run_config.json').write_text(
        json.dumps({'linker': 'v2', 'link_gap': 5, 'scale_levels': [0, 255]}), encoding='utf8')

    rec, out = RF.refine_case(case, tmp_path / 'out', raw, max_gap=5)
    assert rec['n_gaps'] == 1
    assert rec['n_recovered'] == 1
    assert rec['n_rejected'] == 0

    with np.load(Path(out) / 'chunk_00000_0003.npz') as z:
        assert int(z['recovered'].sum()) == 1
        offsets = z['frame_offsets']
        fid2 = int(np.where(z['frame_ids'] == 2)[0][0])
        lo, hi = int(offsets[fid2]), int(offsets[fid2 + 1])
        assert hi - lo == 2
        rec_xy = z['xy_px'][lo:hi][z['recovered'][lo:hi] == 1][0]
    assert np.hypot(rec_xy[0] - 138.0, rec_xy[1] - 126.0) < 3.0
    assert json.loads((Path(out) / 'refine.json').read_text(encoding='utf8'))[
        'n_recovered'] == 1

    scoped, scoped_out = RF.refine_case(case, tmp_path / 'scoped', raw,
                                       max_gap=5, target_frames=[1])
    assert scoped['target_frames'] == [1]
    assert scoped['n_attempts'] == 0
    with np.load(Path(scoped_out) / 'chunk_00000_0003.npz') as z:
        assert np.diff(z['frame_offsets']).tolist() == counts


def _write_case(case, rows):
    frames = _frames(rows)
    case.mkdir(parents=True, exist_ok=True)
    ids = np.asarray([f for f, _ in frames], np.int64)
    counts = [len(rec['xy_px']) for _, rec in frames]
    arrays = {'frame_ids': ids,
              'frame_offsets': np.concatenate([[0], np.cumsum(counts)]).astype(np.int32)}
    for k in frames[0][1]:
        arrays[k] = np.concatenate([rec[k] for _, rec in frames])
    arrays['schema_version'] = np.asarray('chunk/v1')
    np.savez_compressed(case / 'chunk_00000_0005.npz', **arrays)
    (case / 'run_config.json').write_text(
        json.dumps({'linker': 'v2', 'link_gap': 5, 'scale_levels': [0, 255]}),
        encoding='utf8')
    return case


def _same(a, b):
    if a.dtype.kind == 'f':
        return np.array_equal(a, b, equal_nan=True)
    return np.array_equal(a, b)


def test_incremental_request_falls_back_to_full_reference(tmp_path):
    """Compatibility requests cannot silently select the withdrawn splice."""
    raw = tmp_path / 'raw'
    raw.mkdir()
    tracks = {
        0: [(150, 150), (156, 152), (162, 154), (168, 156), (174, 158), (180, 160)],
        1: [(450, 150), (456, 152), (462, 154), (468, 156), (474, 158), (480, 160)],
        2: [(150, 500), (156, 502), (162, 504), (168, 506), (174, 508), (180, 510)],
    }
    for fid in range(6):
        centers = [tracks[t][fid] for t in tracks]
        assert cv2.imwrite(str(raw / ('f_%04d.png' % fid)), _frame(centers, size=900))

    rows = [
        (0, [(tracks[0][0], 0), (tracks[1][0], 1), (tracks[2][0], 2)]),
        (1, [(tracks[1][1], 1), (tracks[2][1], 2)]),                 # interior hole in 0
        (2, [(tracks[0][2], 0), (tracks[2][2], 2)]),                 # boundary hole starts
        (3, [(tracks[0][3], 0), (tracks[2][3], 2)]),
        (4, [(tracks[0][4], 0), (tracks[1][4], 4), (tracks[2][4], 2)]),
        (5, [(tracks[0][5], 0), (tracks[1][5], 4)]),                 # 2 stops at 3 (tail)
    ]
    raw_case = _write_case(tmp_path / 'raw_case' / 'sequences' / 'demo', rows)
    _, case = RL.relink_case(raw_case, tmp_path / 'linked')
    (Path(case) / 'full_summary.json').write_text(
        json.dumps({'segments': 99, 'link_fraction': 0.1}), encoding='utf8')

    inc, inc_out = RF.refine_case(case, tmp_path / 'inc', raw, max_gap=5)
    full, full_out = RF.refine_case(case, tmp_path / 'full', raw, max_gap=5,
                                    incremental=False)
    assert inc['n_recovered'] == full['n_recovered'] > 0
    assert inc['link_mode'] == 'full' and full['link_mode'] == 'full'
    assert inc['link_fallback_reason'] == 'incremental splice is not reference-equivalent'

    with np.load(Path(inc_out) / 'chunk_00000_0005.npz') as a, \
            np.load(Path(full_out) / 'chunk_00000_0005.npz') as b:
        assert sorted(a.files) == sorted(b.files)
        for key in a.files:
            assert _same(a[key], b[key]), key

    for key in ('n_detections', 'n_tracks', 'n_linked_rows', 'n_gap_rows',
                'n_frames'):
        assert inc[key] == full[key], key

    summary = json.loads((Path(inc_out) / 'full_summary.json').read_text(encoding='utf8'))
    assert summary['segments'] == inc['n_tracks']
    assert summary['status'] == 'refined'
    assert summary['count_median'] == 3


def test_splice_compatibility_replays_ema_after_insertion():
    import copy
    rows = [(i, [((x, 100), 0) for x in xs])
            for i, xs in enumerate([[0, 100], [20, 104], [111],
                                     [50, 120], [98, 159]])]
    frames = _frames(rows)
    RL._link_frames(frames, linker='v2', gap=5)
    gap = next(g for g in RF.find_gaps(frames) if g['kind'] == 'interior')
    RF.push_row(dict(frames)[2], {'xy_px': [35, 100], 'radius_px': R})
    items = [{'gap': gap, 'fid': 2, 'row': 1}]
    expected = copy.deepcopy(frames)
    RL._link_frames(expected, linker='v2', gap=5)
    RF.splice_links(frames, items)
    assert np.array_equal(frames[-1][1]['segment_id'], [1, 2])
    for (_, actual), (_, reference) in zip(frames, expected):
        for key in actual:
            assert _same(actual[key], reference[key]), key


def test_refine_keeps_distinct_boundary_predictions(tmp_path, monkeypatch):
    raw = tmp_path / 'raw'
    raw.mkdir()
    for fid in range(3):
        assert cv2.imwrite(str(raw / ('f_%04d.png' % fid)),
                           np.full((700, 700), 45, np.uint8))
    case = _write_case(tmp_path / 'source' / 'sequences' / 'demo',
                       [(f, [((100, 100), 0)]) for f in range(3)])
    def gap(target, endpoint):
        return {'track': 0, 'to_track': target, 'f_lo': 0, 'f_hi': 2,
                'xy_lo': np.array([300., 300.]),
                'xy_hi': np.array(endpoint, float), 'frames': [1],
                'kind': 'boundary'}
    # Same source/span, distinct targets. The first prediction fails; retaining
    # only it would discard a valid recovery from the second prediction.
    monkeypatch.setattr(RF, 'find_gaps', lambda *a, **kw:
                        [gap(1, [320, 300]), gap(2, [340, 300])])
    def fit(image, predicted, radius, **kw):
        if predicted[0] < 315:
            return None
        return {'xy_px': predicted, 'rays': 40, 'rmse': 0.5,
                'offset_from_prediction_px': 0., 'converged': True}
    monkeypatch.setattr(RF, 'fit_local', fit)
    rec, out = RF.refine_case(case, tmp_path / 'result', raw)
    assert rec['n_attempts'] == 2
    assert rec['n_recovered'] == 1
    assert rec['attempts'][0]['accepted'] is False
    assert rec['attempts'][1]['accepted'] is True


@pytest.mark.parametrize('xs,max_gap,insertions', [
    ([[0], [20], [], [], [], [], [120]], 5, [(2, 28)]),
    ([[0], [], [], [], [], [], [], [0]], 6, [(1, 0)]),
    ([[0] if f in (0, 6, 12) else [] for f in range(13)], 5, None),
])
def test_reference_fallback_partial_long_and_boundary_chain(xs, max_gap, insertions):
    import copy
    frames = _frames([(f, [((x, 100), 0) for x in row])
                      for f, row in enumerate(xs)])
    RL._link_frames(frames, linker='v2', gap=5)
    gaps = RF.find_gaps(frames, max_gap=max_gap)
    recovered = []
    for gap in gaps:
        for fid in gap['frames']:
            selected = None if insertions is None else dict(insertions)
            if selected is not None and fid not in selected:
                continue
            xy = RF.predict(gap, fid) if selected is None else [selected[fid], 100]
            frame = dict(frames)[fid]
            RF.push_row(frame, {'xy_px': xy, 'radius_px': R})
            recovered.append({'gap': gap, 'fid': fid, 'row': len(frame['xy_px']) - 1})
    assert recovered
    reference = copy.deepcopy(frames)
    RL._link_frames(reference, linker='v2', gap=5)
    RF.splice_links(frames, recovered, gap=5)
    for (_, actual), (_, expected) in zip(frames, reference):
        for key in actual:
            assert _same(actual[key], expected[key]), key


def test_detector_recovery_finds_a_partly_covered_disc():
    # The template peak dies when a neighbour covers part of the rim, but the disc
    # still has a clean marker and enough rays for a local fit at a Hough seed.
    im = _frame([(300, 350), (362, 350)])
    cv2.circle(im, (330, 350), 30, 220, -1)
    rows = RF._recover_rows(im, {'xy_px': np.array([[300, 350]], np.float32)},
                            np.ones(im.shape, bool), [R],
                            dict(RF.RECOVER_DEFAULTS), dict(RF.DEFAULTS))
    assert len(rows) == 1
    fit, r = rows[0]
    assert abs(float(fit['xy_px'][0]) - 362) < 6
    assert abs(float(fit['xy_px'][1]) - 350) < 6
    assert r == R


def test_detector_recovery_respects_the_mask():
    # A seed inside a frozen-disc bite must not produce a row, or every screw in the
    # wall band would be re-added as a particle.
    im = _frame([(300, 350), (362, 350)])
    mask = np.ones(im.shape, np.uint8)
    cv2.circle(mask, (362, 350), 45, 0, -1)
    rows = RF._recover_rows(im, {'xy_px': np.array([[300, 350]], np.float32)},
                            mask.astype(bool), [R], dict(RF.RECOVER_DEFAULTS),
                            dict(RF.DEFAULTS))
    assert rows == []


def test_head_fill_walks_back_from_the_first_detection():
    # A track that only starts at frame 3: the walk back should fit frames 0-2
    # from the local disc, one frame at a time.
    rows = [(f, [((300.0 + (f - 3), 350.0), 0)]) for f in range(3, 7)]
    frames = _frames(rows)
    template = frames[0][1]
    for f in (0, 1, 2):
        frames.insert(f, (f, {k: v[:0] for k, v in template.items()}))
    by_fid = dict(frames)
    images = {f: _frame([(300.0 + (f - 3), 350.0)]) for f in range(7)}
    filled = RF._head_fill(frames, by_fid, lambda f: images[f], 5,
                           dict(RF.DEFAULTS), R)
    assert len(filled) == 1
    assert filled[0][2] == 3
    for f in (0, 1, 2):
        assert len(by_fid[f]['xy_px']) == 1
        assert abs(float(by_fid[f]['xy_px'][0][0]) - (300.0 + (f - 3))) < 3


def test_rim_recovery_uses_selected_frames_after_head_fill(tmp_path):
    existing = (150, 350)
    late_track = (320, 350)
    image_only = (530, 350)
    excluded = (530, 520)
    image = _frame([existing, late_track, image_only, excluded])
    raw = tmp_path / 'raw'
    raw.mkdir()
    for f in range(3):
        assert cv2.imwrite(str(raw / ('f_%04d.png' % f)), image)
    mask = np.full(image.shape, 255, np.uint8)
    cv2.circle(mask, excluded, 45, 0, -1)
    mask_path = tmp_path / 'mask.png'
    assert cv2.imwrite(str(mask_path), mask)

    case = tmp_path / 'in' / 'sequences' / 'demo'
    case.mkdir(parents=True)
    frames = _frames([(0, [(existing, 0)]),
                      (1, [(existing, 0), (late_track, 1)]),
                      (2, [(existing, 0), (late_track, 1)])])
    source = case / 'chunk_00000_00002.npz'
    arrays = {k: np.concatenate([rec[k] for _, rec in frames]) for k in frames[0][1]}
    np.savez_compressed(source, **arrays, frame_ids=np.arange(3),
                        frame_offsets=np.array([0, 1, 3, 5]), schema_version=np.asarray('chunk/v1'))
    source_bytes = source.read_bytes()
    (case / 'run_config.json').write_text(
        json.dumps({'linker': 'v2', 'link_gap': 5, 'scale_levels': [0, 255]}), encoding='utf8')
    (case / 'dataset.json').write_text(
        json.dumps({'boundary': {'mask': str(mask_path)}}), encoding='utf8')

    out = tmp_path / 'out'
    assert main(['refine', '--case-dir', str(case), '--raw', str(raw), '--out', str(out),
                 '--head-fill', '2', '--recover-rim', '0']) == 0
    seq = out / 'sequences' / case.name
    report = json.loads((seq / 'refine.json').read_text(encoding='utf8'))
    assert report['recovery']['requested_frames'] == [0]
    assert report['recovery']['seed_method'] == 'masked_rim'
    assert report['recovery']['frames'] == [{'frame': 0, 'n': 1}]
    with np.load(seq / source.name, allow_pickle=False) as z:
        assert np.diff(z['frame_offsets']).tolist() == [3, 2, 2]
        assert np.linalg.norm(z['xy_px'][:3] - image_only, axis=1).min() < 2
        assert z['recovered'][:3].sum() == 2
        assert np.array_equal(z['xy_px'][0], existing)
    assert source.read_bytes() == source_bytes
