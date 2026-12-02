"""Shared, read-only checks for operator review and independent algorithm acceptance."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

KINDS = {
    'triangle_false_positive', 'boundary_false_positive', 'false_positive',
    'miss', 'size', 'orientation', 'active_anchor', 'link_gap', 'id_swap',
    'detector_disagreement', 'boundary_calibration', 'coverage',
}
STATES = {'pending', 'confirmed', 'corrected', 'rejected', 'unresolved'}
METRICS = {'false_positives', 'misses', 'classification_errors', 'link_gaps',
           'id_swaps', 'active_id_errors'}
TRUTH_SCOPE = 'full_frame_detection_and_identity'
TRACKING_SCOPE = 'full_duration_particle_centres_and_temporal_tracks'


def sha256(path):
    with path.open('rb') as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
        return h.hexdigest()


def review_frames(path, case):
    """Select explicit locations, including equal-count frames; never decide from counts."""
    record = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if record.get('schema') != 'vibrotrack/review-record/v1':
        raise ValueError('unsupported review-record schema')
    events = record['events']
    ids = set()
    frames = {}
    for e in events:
        if not e['id'] or e['id'] in ids or e['kind'] not in KINDS or e['state'] not in STATES:
            raise ValueError('invalid or duplicate review event: %s' % e)
        ids.add(e['id'])
        f = e['frames']
        if not f or any(type(i) is not int or i < 0 for i in f):
            raise ValueError('each event needs explicit zero-based frames')
        if e['case'] == case and e['state'] in ('pending', 'unresolved'):
            for i in f:
                frames.setdefault(i, []).append({k: e[k] for k in ('id', 'kind', 'state', 'evidence', 'decision', 'title', 'focus_frames',
                     'trajectory_seed_by_frame', 'recovered_candidates_by_frame', 'parent_location_by_frame') if k in e})
    return frames


def continuity(case_dir, expected_n, expected_frames):
    """Check full coverage and one-to-one adjacent predecessors, not physical truth."""
    paths = sorted(Path(case_dir).glob('chunk_*.npz'))
    if not paths or expected_n <= 0 or expected_frames <= 0:
        raise ValueError('need linked chunks and positive expected counts')
    problems = {}
    def flag(frame, kind, n=1):
        problems.setdefault(frame, {})[kind] = int(n)

    next_frame, next_row = 0, 0
    prior_ids = np.empty(0, np.int64)
    for path in paths:
        with np.load(path, allow_pickle=False) as z:
            frames, offsets = z['frame_ids'], z['frame_offsets']
            ids, prev, valid = z['segment_id'], z['previous_detection'], z['link_valid']
            xy, center = z['xy_px'], z['center_valid']
            gap = z['gap_frames'] if 'gap_frames' in z else None
            base = int(z['global_detection_offset']) if 'global_detection_offset' in z else 0
            if (base != next_row or offsets.shape != (len(frames)+1,)
                    or offsets[0] != 0 or offsets[-1] != len(ids)
                    or np.any(np.diff(offsets) < 0)
                    or any(a.shape != (len(ids),) for a in (ids, prev, valid, center))
                    or xy.shape != (len(ids), 2) or (gap is not None and gap.shape != (len(ids),))):
                raise ValueError('invalid row layout: %s' % path)
            for frame, lo, hi in zip(frames, offsets[:-1], offsets[1:]):
                frame = int(frame)
                if frame != next_frame:
                    raise ValueError('missing/duplicate frame at %s, got %s' % (next_frame, frame))
                cur, p, v = ids[lo:hi], prev[lo:hi], valid[lo:hi].astype(bool)
                n = len(cur)
                if n != expected_n:
                    flag(frame, 'observations', n)
                if len(np.unique(cur)) != n or np.any(cur < 0):
                    flag(frame, 'duplicate_or_unassigned_ids')
                bad_center = ~center[lo:hi].astype(bool) | ~np.isfinite(xy[lo:hi]).all(axis=1)
                if np.any(bad_center):
                    flag(frame, 'invalid_centers', np.sum(bad_center))
                if frame == 0:
                    if np.any(v | (p != -1)):
                        flag(frame, 'unexpected_initial_predecessor')
                    if gap is not None and np.any(gap[lo:hi] != 0):
                        flag(frame, 'unexpected_initial_gap')
                else:
                    j = p - (next_row - len(prior_ids))
                    adjacent = v & (j >= 0) & (j < len(prior_ids))
                    if not np.all(adjacent):
                        flag(frame, 'missing_or_nonadjacent_predecessor', np.sum(~adjacent))
                    if gap is not None and np.any(adjacent & (gap[lo:hi] != 1)):
                        flag(frame, 'inconsistent_adjacent_gap', np.sum(adjacent & (gap[lo:hi] != 1)))
                    jj = j[adjacent]
                    unique = len(np.unique(jj))
                    if unique != len(jj):
                        flag(frame, 'reused_predecessor', len(jj)-unique)
                    if unique != len(prior_ids):
                        flag(frame, 'prior_rows_without_successor', len(prior_ids)-unique)
                    different = cur[adjacent] != prior_ids[jj]
                    if np.any(different):
                        flag(frame, 'predecessor_id_mismatch', np.sum(different))
                next_frame += 1
                next_row += n
                prior_ids = cur
    if next_frame != expected_frames:
        flag(next_frame, 'expected_frames', expected_frames)
    return {'schema': 'vibrotrack/continuity/v1', 'structural_pass': not problems,
            'case': Path(case_dir).name, 'frames': next_frame, 'expected_frames': expected_frames,
            'expected_n': expected_n, 'rows': next_row, 'flagged_frames': problems,
            'chunks': {p.name: sha256(p) for p in paths},
            'physical_identity_verified': False}


def merge_decisions(record_path, actions_path, case_dir):
    p = Path(record_path)
    d = json.loads(p.read_text(encoding='utf-8-sig'))
    log = json.loads(Path(actions_path).read_text(encoding='utf-8-sig'))
    case = Path(case_dir).name
    chunks = [{'file': f.name, 'sha256': sha256(f)} for f in sorted(Path(case_dir).glob('chunk_*.npz'))]
    review_frames(p, case)
    if (log.get('schema') != 'review-actions/v1' or log.get('review_record_sha256') != sha256(p)
            or not chunks or log.get('case') != case or log.get('source_chunks') != chunks):
        raise ValueError('actions are not bound to this review record and candidate')
    if d.get('approval', {}).get('confirmed'):
        raise ValueError('approved review is immutable; open a new review revision')
    events = {e['id']: e for e in d['events'] if e['case'] == case}
    seen = set()
    for e in log.get('event_decisions', []):
        key = e['id']
        if key in seen or key not in events or e['state'] not in STATES or not isinstance(e['decision'], str):
            raise ValueError('invalid event decision: %s' % e)
        if events[key]['state'] not in ('pending', 'unresolved'):
            raise ValueError('cannot change a closed decision: %s' % key)
        if e['state'] != 'pending' and not e['decision'].strip():
            raise ValueError('record original-image rationale for %s' % key)
        seen.add(key)
        events[key].update(state=e['state'], decision=e['decision'],
                           decision_source_sha256=sha256(Path(actions_path)))
    return d


def _approval_blockers(result, record, scope):
    a = record.get('approval', {})
    blockers = []
    if not result['structural_pass']:
        blockers.append('continuity check failed')
    if a.get('case') != result['case'] or a.get('source_chunks') != result['chunks']:
        blockers.append('operator approval does not bind to current case and chunks')
    if not a.get('operator') or not a.get('approval_ref') or a.get('confirmed') is not True:
        blockers.append('operator has not confirmed the candidate')
    if a.get('frame_range') != [0, result['expected_frames'] - 1] or a.get('scope') != scope:
        blockers.append('operator approval does not cover the full range at the required scope')
    if any(e['case'] == result['case'] and e['state'] in ('pending', 'unresolved') for e in record['events']):
        blockers.append('unresolved review events')
    return blockers


def check_truth(case_dir, record_path, expected_n, expected_frames):
    r = continuity(case_dir, expected_n, expected_frames)
    d = json.loads(Path(record_path).read_text(encoding='utf-8-sig'))
    review_frames(record_path, r['case'])
    blockers = _approval_blockers(r, d, TRUTH_SCOPE)
    return {'archive_gate_pass': not blockers, 'blockers': blockers, 'continuity': r,
            'note': 'Operator review is recorded, not inferred; this command never freezes files.'}


def _motion_limit(value):
    if type(value) not in (int, float) or not np.isfinite(value) or value <= 0:
        raise ValueError('max_step_px must be a finite positive displacement in pixels')
    return float(value)


def _measure_motion(case_dir, continuity_report, limit):
    """Measure the displacement along actual adjacent predecessors from the coordinates."""
    if not continuity_report['structural_pass']:
        return {'motion_pass': False, 'blockers': ['continuity check failed']}
    largest = None
    previous_xy = None
    previous_start = 0
    rows = links = over_limit = inconsistent = 0
    flagged_frames = {}
    for path in sorted(Path(case_dir).glob('chunk_*.npz')):
        with np.load(path, allow_pickle=False) as z:
            xy, offsets, frames = z['xy_px'], z['frame_offsets'], z['frame_ids']
            predecessor, stored = z['previous_detection'], z['step_px']
            if stored.shape != (len(xy),):
                raise ValueError('invalid step_px layout: ' + str(path))
            for frame, lo, hi in zip(frames, offsets[:-1], offsets[1:]):
                points = xy[lo:hi].astype(np.float64)
                if previous_xy is not None:
                    j = predecessor[lo:hi] - previous_start
                    delta = points - previous_xy[j]
                    distance = np.hypot(delta[:, 0], delta[:, 1])
                    links += len(distance)
                    bad_step = int(np.count_nonzero(~np.isclose(stored[lo:hi], distance, rtol=1e-6, atol=1e-4)))
                    over = int(np.count_nonzero(distance > limit)) if limit is not None else 0
                    inconsistent += bad_step
                    over_limit += over
                    if over or bad_step:
                        flagged_frames[int(frame)] = {'over_limit': over, 'step_px_mismatches': bad_step}
                    k = int(np.argmax(distance))
                    if largest is None or float(distance[k]) > largest['step_px']:
                        largest = {'frame': int(frame), 'row': int(rows + lo + k),
                                   'step_px': float(distance[k])}
                previous_xy, previous_start = points, rows + lo
            rows += len(xy)
    return {'motion_pass': inconsistent == 0 and over_limit == 0,
            'adjacent_links': links, 'largest_step': largest, 'max_step_px': limit,
            'over_limit': over_limit, 'step_px_mismatches': inconsistent, 'flagged_frames': flagged_frames}


def check_motion(case_dir, expected_n, expected_frames, max_step_px=None):
    """Return a chunk-bound continuity and displacement report."""
    limit = _motion_limit(max_step_px) if max_step_px is not None else None
    result = continuity(case_dir, expected_n, expected_frames)
    return {'schema': 'vibrotrack/motion/v1', 'continuity': result,
            **_measure_motion(case_dir, result, limit)}


def _batch_file(root, parent, relative):
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
        raise ValueError('archive evidence paths must be relative to the batch or review record')
    path = (parent / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError('archive evidence is missing or outside the batch: ' + relative)
    return path


def check_archive_review(batch_dir, manifest_path, level):
    """Check every staged case against a portable, version-bound review manifest."""
    root = Path(batch_dir).resolve()
    manifest_path = Path(manifest_path).resolve()
    if level not in ('tracking', 'truth') or not manifest_path.is_relative_to(root):
        raise ValueError('approval manifest must be in the batch for a tracking or truth archive')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8-sig'))
    if manifest.get('schema') != 'vibrotrack/archive-review/v1':
        raise ValueError('unsupported archive review manifest')
    chosen = manifest['cases']
    case_names = [c['case'] for c in chosen]
    actual_names = {p.name for p in (root / 'sequences').iterdir() if p.is_dir()}
    if not chosen or len(set(case_names)) != len(chosen) or set(case_names) != actual_names:
        raise ValueError('archive review must cover every batch case exactly once')
    inventory_ref = manifest['source_inventory']
    inventory_path = _batch_file(root, root, inventory_ref['path'])
    if sha256(inventory_path) != inventory_ref['sha256']:
        raise ValueError('source inventory hash does not match the manifest')
    inventory = json.loads(inventory_path.read_text(encoding='utf-8-sig'))['cases']
    sources = {e['case']: e for e in inventory}
    if len(sources) != len(inventory) or not actual_names <= sources.keys():
        raise ValueError('source inventory lacks unique entries for the batch cases')

    reports = []
    scope = TRUTH_SCOPE if level == 'truth' else TRACKING_SCOPE
    for selected in chosen:
        name = selected['case']
        n, frames = selected['expected_n'], selected['expected_frames']
        if type(n) is not int or type(frames) is not int or n <= 0 or frames <= 0:
            raise ValueError('archive review requires positive declared counts: ' + name)
        case_dir = root / 'sequences' / name
        dataset = json.loads((case_dir / 'dataset.json').read_text(encoding='utf-8-sig'))
        source = sources[name]
        raw = (dataset.get('retention') or {}).get('raw_path')
        if (dataset.get('case') != name or dataset.get('n_frames') != frames or source['frames'] != frames
                or not raw or Path(raw) != Path(source['raw'])):
            raise ValueError('case dataset does not match the source inventory or frame range: ' + name)
        path = _batch_file(root, root, selected['review_record'])
        record = json.loads(path.read_text(encoding='utf-8-sig'))
        review_frames(path, name)
        if any(e['case'] != name or max(e['frames']) >= frames for e in record['events']):
            raise ValueError('review record has events outside the approved case or frame range: ' + name)
        result = continuity(case_dir, n, frames)
        blockers = _approval_blockers(result, record, scope)
        if blockers:
            raise ValueError(name + ': ' + '; '.join(blockers))
        approval = record['approval']
        evidence = _batch_file(root, path.parent, approval['approval_ref'])
        if sha256(evidence) != approval.get('approval_ref_sha256'):
            raise ValueError('operator approval evidence hash does not match the review record: ' + name)
        motion = None
        if level == 'tracking' or 'max_step_px' in approval:
            motion = _measure_motion(case_dir, result, _motion_limit(approval.get('max_step_px')))
            if not motion['motion_pass']:
                frames_with_flags = list(motion['flagged_frames'])[:10]
                raise ValueError(name + ': displacement exceeds the approved limit or differs from step_px; '
                                 'first flagged frames: ' + str(frames_with_flags))
        reports.append({'case': name, 'review_record': path.relative_to(root).as_posix(),
                        'review_record_sha256': sha256(path), 'approval_ref_sha256': sha256(evidence),
                        'continuity': result, 'motion': motion})
    return {'schema': 'vibrotrack/archive-acceptance/v1', 'archive_level': level,
            'review_manifest_sha256': sha256(manifest_path), 'cases': reports}


def check_acceptance(record_path):
    """Validate a conservative independent A/B record, not infer metrics from disagreement."""
    p = Path(record_path)
    d = json.loads(p.read_text(encoding='utf-8-sig'))
    if d.get('schema') != 'vibrotrack/algorithm-acceptance/v1':
        raise ValueError('invalid acceptance schema')
    blockers = []
    inputs = ['frozen_manifest', 'operator_approval', 'plan', 'baseline_output',
              'candidate_output', 'comparison_report']
    for name in inputs:
        a = d['artifacts'][name]
        target = p.parent / a['path']
        if not target.is_file() or sha256(target) != a['sha256']:
            blockers.append('missing or changed artifact: '+name)
    if not blockers:
        frozen = json.loads((p.parent / d['artifacts']['frozen_manifest']['path']).read_text(encoding='utf-8-sig'))
        approved = json.loads((p.parent / d['artifacts']['operator_approval']['path']).read_text(encoding='utf-8-sig'))
        a = approved.get('approval', {})
        prefix = 'sequences/' + str(a.get('case')) + '/'
        hashes = {m['path'][len(prefix):]: m['sha256'] for m in frozen.get('files', [])
                  if m['path'].startswith(prefix + 'chunk_') and m['path'].endswith('.npz')}
        if (frozen.get('schema_version') != 'frozen/v1' or not hashes
                or a.get('source_chunks') != hashes or not a.get('operator')
                or not a.get('approval_ref') or a.get('confirmed') is not True
                or frozen.get('archive_level') not in (None, 'truth')
                or a.get('scope') != TRUTH_SCOPE
                or approved.get('schema') != 'vibrotrack/review-record/v1'
                or any(e['case'] == a['case'] and e['state'] in ('pending', 'unresolved')
                       for e in approved.get('events', []))):
            blockers.append('frozen manifest does not bind to approved truth')
    if d['dataset_role'] != 'independent_holdout' or d['used_for_tuning'] is not False:
        blockers.append('not an independent holdout')
    if d['full_range_compared'] is not True or d['operator_review_complete'] is not True:
        blockers.append('incomplete comparison or adjudication')
    if type(d['unresolved']) is not int or d['unresolved'] != 0:
        blockers.append('unresolved cases')
    if type(d['target_fixed']) is not int or d['target_fixed'] <= 0:
        blockers.append('no demonstrated target improvement')
    for metric in sorted(METRICS):
        n = d['new_errors'].get(metric)
        if type(n) is not int or n != 0:
            blockers.append('nonzero or missing new errors: '+metric)
    return {'record_check_pass': not blockers, 'blockers': blockers,
            'note': 'Checks recorded evidence and defaults; does not certify its truth or authorize release.'}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest='command', required=True)
    q = sub.add_parser('continuity')
    q.add_argument('--case-dir', required=True)
    q.add_argument('--expected-n', type=int, required=True)
    q.add_argument('--expected-frames', type=int, required=True)
    q.add_argument('--out')
    motion = sub.add_parser('motion')
    motion.add_argument('--case-dir', required=True)
    motion.add_argument('--expected-n', type=int, required=True)
    motion.add_argument('--expected-frames', type=int, required=True)
    motion.add_argument('--max-step-px', type=float)
    motion.add_argument('--out')
    t = sub.add_parser('truth')
    t.add_argument('--case-dir', required=True)
    t.add_argument('--expected-n', type=int, required=True)
    t.add_argument('--expected-frames', type=int, required=True)
    t.add_argument('--review-record', required=True)
    m = sub.add_parser('merge-decisions')
    m.add_argument('--review-record', required=True)
    m.add_argument('--actions', required=True)
    m.add_argument('--case-dir', required=True)
    m.add_argument('--out', required=True)
    a = sub.add_parser('acceptance')
    a.add_argument('record')
    args = ap.parse_args(argv)
    if args.command in ('continuity', 'motion'):
        if args.command == 'motion':
            r = check_motion(args.case_dir, args.expected_n, args.expected_frames, args.max_step_px)
            passed = r['motion_pass']
        else:
            r = continuity(args.case_dir, args.expected_n, args.expected_frames)
            passed = r['structural_pass']
        if args.out:
            with open(args.out, 'x', encoding='utf-8') as f:
                json.dump(r, f, indent=2)
                f.write('\n')
        else:
            print(json.dumps(r, indent=2))
        return 0 if passed else 1
    if args.command == 'merge-decisions':
        d = merge_decisions(args.review_record, args.actions, args.case_dir)
        with open(args.out, 'x', encoding='utf-8') as f:
            json.dump(d, f, indent=2, ensure_ascii=False)
            f.write('\n')
        return 0
    if args.command == 'truth':
        r = check_truth(args.case_dir, args.review_record, args.expected_n, args.expected_frames)
        print(json.dumps(r, indent=2))
        return 0 if r['archive_gate_pass'] else 1
    r = check_acceptance(args.record)
    print(json.dumps(r, indent=2))
    return 0 if r['record_check_pass'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
