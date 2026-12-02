import json

import numpy as np
import pytest

from vibrotrack import review
from vibrotrack.review_workflow import check_acceptance, check_motion, check_truth, continuity, main, review_frames, sha256, METRICS


def fixture_case(tmp_path, prev=(-1, -1, 0, 1), ids=(4, 7, 4, 7)):
    d = tmp_path / 'case'
    d.mkdir()
    np.savez(d/'chunk_00000_00001.npz', frame_ids=[0, 1], frame_offsets=[0, 2, 4],
             segment_id=ids, previous_detection=prev, link_valid=[0, 0, 1, 1],
             xy_px=[[10,10], [30,10], [11,10], [31,10]], center_valid=[1,1,1,1],
             radius_px=[5,5,5,5])
    return d


def save(path, data):
    path.write_text(json.dumps(data), encoding='utf-8')
    return path


def test_counts_correct_do_not_hide_bad_links(tmp_path):
    d = fixture_case(tmp_path, prev=(-1, -1, 0, 0))
    r = continuity(d, 2, 2)
    assert not r['structural_pass'] and r['flagged_frames'][1]['reused_predecessor'] == 1
    assert r['flagged_frames'][1]['prior_rows_without_successor'] == 1
    assert r['flagged_frames'][1]['predecessor_id_mismatch'] == 1


def test_motion_checks_the_real_predecessor_across_chunks(tmp_path):
    case = tmp_path / 'linked'
    case.mkdir()
    np.savez(case / 'chunk_00000_00000.npz', frame_ids=[0], frame_offsets=[0, 2],
             segment_id=[2, 7], previous_detection=[-1, -1], link_valid=[False, False],
             gap_frames=[0, 0], xy_px=[[1., 2.], [10., 10.]], center_valid=[True, True], step_px=[np.nan, np.nan])
    np.savez(case / 'chunk_00001_00001.npz', frame_ids=[1], frame_offsets=[0, 2], global_detection_offset=2,
             segment_id=[7, 2], previous_detection=[1, 0], link_valid=[True, True],
             gap_frames=[1, 1], xy_px=[[10., 11.], [4., 6.]], center_valid=[True, True], step_px=[1., 4.])
    result = check_motion(case, 2, 2, max_step_px=4.5)
    assert result['continuity']['structural_pass']
    assert not result['motion_pass']
    assert result['largest_step'] == {'frame': 1, 'row': 3, 'step_px': 5.}
    assert result['flagged_frames'] == {1: {'over_limit': 1, 'step_px_mismatches': 1}}


def test_equal_count_still_queues_explicit_problem(tmp_path):
    d = fixture_case(tmp_path)
    event = {'id': 'case-1-A', 'case': 'case', 'frames': [1], 'kind': 'id_swap', 'state': 'pending'}
    p = save(tmp_path/'review.json', {'schema': 'vibrotrack/review-record/v1', 'events': [event]})
    r, _ = review.build_queue(d, expected_count=2, extra_frames=review_frames(p, 'case'))
    assert [(f['frame'], f['reason']) for f in r['frames']] == [(1, 'explicit_review')]
    assert r['frames'][0]['review_events'][0]['id'] == event['id']
    with pytest.raises(ValueError, match='outside'):
        review.build_queue(d, expected_count=2, extra_frames={2: []})


def test_truth_binds_full_operator_approval_to_final_chunks(tmp_path):
    d = fixture_case(tmp_path)
    r = continuity(d, 2, 2)
    assert r['structural_pass'] and not r['physical_identity_verified']
    rec = {'schema': 'vibrotrack/review-record/v1', 'events': [], 'approval': {
        'case': 'case', 'operator': 'fixture', 'approval_ref': 'simulated-approval', 'confirmed': True,
        'scope': 'full_frame_detection_and_identity', 'frame_range': [0, 1], 'source_chunks': r['chunks']}}
    p = save(tmp_path/'review.json', rec)
    assert main(['truth', '--case-dir', str(d), '--expected-n', '2', '--expected-frames', '2',
                 '--review-record', str(p)]) == 0
    rec['approval']['frame_range'] = [1, 1]
    assert not check_truth(d, save(p, rec), 2, 2)['archive_gate_pass']


def test_curate_refuses_stale_actions(tmp_path):
    d = fixture_case(tmp_path)
    actions = save(tmp_path/'actions.json', {'schema': 'review-actions/v1', 'case': 'case',
                                             'source_chunks': [], 'actions': []})
    with pytest.raises(ValueError, match='source chunks changed'):
        review.apply_actions(d, actions, tmp_path/'curated')
    assert not (tmp_path/'curated').exists()


def test_acceptance_refuses_tuning_and_regression(tmp_path):
    d = fixture_case(tmp_path)
    chunks = continuity(d, 2, 2)['chunks']
    frozen = save(tmp_path/'frozen.json', {'schema_version': 'frozen/v1', 'files': [
        {'path': 'sequences/case/'+name, 'sha256': digest} for name, digest in chunks.items()]})
    approval = save(tmp_path/'approval.json', {'schema': 'vibrotrack/review-record/v1', 'events': [],
        'approval': {'case': 'case', 'operator': 'fixture', 'approval_ref': 'simulated',
                     'confirmed': True, 'scope': 'full_frame_detection_and_identity', 'source_chunks': chunks}})
    assets = {'frozen_manifest': frozen, 'operator_approval': approval}
    assets.update({name: save(tmp_path/(name+'.json'), {}) for name in
                   ('plan', 'baseline_output', 'candidate_output', 'comparison_report')})
    rec = {'schema': 'vibrotrack/algorithm-acceptance/v1', 'dataset_role': 'independent_holdout',
           'used_for_tuning': False, 'full_range_compared': True, 'operator_review_complete': True,
           'unresolved': 0, 'target_fixed': 1, 'new_errors': dict.fromkeys(METRICS, 0),
           'artifacts': {k: {'path': p.name, 'sha256': sha256(p)} for k, p in assets.items()}}
    p = save(tmp_path/'accept.json', rec)
    assert check_acceptance(p)['record_check_pass']
    rec['new_errors']['misses'] = 1
    rec['used_for_tuning'] = True
    assert len(check_acceptance(save(p, rec))['blockers']) == 2
    rec['new_errors']['misses'] = 0
    rec['used_for_tuning'] = False
    assets['comparison_report'].write_text('changed')
    assert not check_acceptance(save(p, rec))['record_check_pass']


def test_merge_operator_decision_is_hash_bound(tmp_path):
    from vibrotrack.review_workflow import merge_decisions
    d = fixture_case(tmp_path)
    chunk = next(d.glob('chunk_*.npz'))
    event = {'id': 'case-0-A', 'case': 'case', 'frames': [0], 'kind': 'active_anchor', 'state': 'pending'}
    p = save(tmp_path/'review.json', {'schema': 'vibrotrack/review-record/v1', 'events': [event]})
    log = {'schema': 'review-actions/v1', 'case': 'case', 'review_record_sha256': sha256(p),
           'source_chunks': [{'file': chunk.name, 'sha256': sha256(chunk)}],
           'event_decisions': [{'id': event['id'], 'state': 'confirmed', 'decision': 'Matched visible RGB mark'}]}
    a = save(tmp_path/'actions.json', log)
    assert merge_decisions(p, a, d)['events'][0]['state'] == 'confirmed'
    log['review_record_sha256'] = 'stale'
    with pytest.raises(ValueError, match='not bound'):
        merge_decisions(p, save(a, log), d)


def test_review_trajectory_uses_actual_predecessor_not_equal_segment():
    def observations(row, ids, prev):
        return dict(review_row=np.array(row), segment_id=np.array(ids),
                    previous_detection=np.array(prev), link_valid=np.array(prev) >= 0,
                    xy_px=np.array([[10., 20.], [30., 40.]]))
    rows = {10: observations([100, 101], [4, 7], [-1, -1]),
            11: observations([102, 103], [4, 7], [101, 100])}
    event = {'id': 'swap', 'kind': 'id_swap',
             'trajectory_seed_by_frame': {'11': [{'xy_px': [10., 20.], 'segment_id': 4}]}}
    frames = [{'frame': f, 'review_events': [event]} for f in rows]
    review._attach_trajectory_evidence(frames, rows)
    target = frames[1]['review_tracks']['swap']
    assert target['available']
    assert target['nodes'][0]['row'] == 102
    assert target['nodes'][0]['predecessor']['row'] == 101
    assert target['nodes'][0]['predecessor']['segment_id'] == 7


def test_review_trajectory_without_seed_never_guesses():
    frame = {'frame': 0, 'review_events': [{'id': 'gap', 'kind': 'link_gap'}]}
    review._attach_trajectory_evidence([frame], {0: {}})
    assert frame['review_tracks']['gap'] == {'available': False, 'nodes': []}
