"""Command line interface for vibrotrack."""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import json
import sys
import traceback

import cv2
from pathlib import Path

import numpy as np
from PIL import Image

from . import audit as audit_mod
from . import batch as batch_mod
from . import boundary
from . import count as count_mod
from . import detect as X
from . import detect2 as D2
from . import geometry as G
from . import pipeline
from . import refine as refine_mod
from . import review as review_mod
from . import relink as relink_mod
from . import schema
from . import visualize
from .config import load_config


def _parse_centre(text):
    parts = [float(x) for x in str(text).replace(';', ',').split(',')]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError('centre must be "x,y"')
    return parts


def _seed_centre(xy, mask_path):
    if mask_path:
        from PIL import Image
        a = np.asarray(Image.open(mask_path)) > 0
        ys, xs = np.where(a)
        if len(xs):
            return [float(xs.mean()), float(ys.mean())]
    xy = np.asarray(xy, float)
    return [float(np.median(xy[:, 0])), float(np.median(xy[:, 1]))]


def _load_case_xy(case_dir, with_radius=False):
    files = sorted(Path(case_dir).glob('chunk_*.npz'))
    if not files:
        raise FileNotFoundError('no chunk_*.npz in %s' % case_dir)
    xy, counts, radii = [], [], []
    for f in files:
        with np.load(f, allow_pickle=False) as z:
            xy.append(z['xy_px'])
            counts.append(np.diff(z['frame_offsets']))
            if with_radius and 'radius_px' in z.files:
                radii.append(z['radius_px'])
    xy = np.concatenate(xy)
    counts = np.concatenate(counts)
    if with_radius:
        return xy, counts, (np.concatenate(radii) if radii else None)
    return xy, counts


def _load_extract_config(args):
    cfg = load_config(args.config, base_dir=args.base_dir)
    for key, value in (('fps', args.fps), ('px_per_mm', args.px_per_mm),
                       ('diameter_mm', args.diameter_mm), ('workers', args.workers),
                       ('shard', args.shard), ('prior_frames', args.prior_frames),
                       ('shard_overlap', args.shard_overlap), ('prior_mode', args.prior_mode)):
        if value is not None:
            setattr(cfg, key, value)
    if args.n_particles is not None:
        cfg.nominal_n = int(args.n_particles)
    if args.wall_model is not None:
        cfg.wall_model = args.wall_model
    if args.wall_band is not None:
        cfg.wall_band = int(args.wall_band)
    if args.mask:
        cfg.boundary_mask = Path(args.mask).expanduser().resolve()
    return cfg


def _extract(args, case_id, **run_options):
    rec = pipeline.run_case(
        args.raw, args.out, lambda: _load_extract_config(args), case_id=case_id, nframes=args.nframes,
        workers=args.workers, shard=args.shard, detector=args.detector,
        linker=args.linker, wall_band=args.wall_band, wall_model=args.wall_model,
        strict_io=args.strict_io, no_link=args.no_link, limit_shards=args.limit_shards,
        dataset_id=args.dataset_id, project=args.project, campaign=args.campaign,
        acquired_at=args.acquired_at, operator=args.operator,
        **run_options,
    )
    return rec, Path(args.out) / 'sequences' / case_id


def _cmd_extract(args):
    case_id = args.case_id if args.case_id is not None else Path(args.raw).name
    if args.jsonl:
        return _extract_jsonl(args, case_id)
    rec, case_dir = _extract(args, case_id)
    print('dataset: %s' % rec['dataset_id'])
    print('case:    %s' % rec['case'])
    print('frames:  %s' % rec['n_frames'])
    print('out:     %s' % case_dir)
    return 0


def _extract_jsonl(args, case_id):
    stdout = sys.stdout
    processed_frames = 0

    def emit(record):
        nonlocal processed_frames
        if record['event'] == 'progress' and record['stage'] == 'detect':
            processed_frames = record['done']
        print(json.dumps({'schema': 'extract-event/v1', **record}, allow_nan=False),
              file=stdout, flush=True)

    emit({'event': 'start', 'case': case_id, 'raw': args.raw, 'output': args.out})
    try:
        # File discovery emits warnings directly. Keep them and the existing
        # human-readable progress off the JSONL stream.
        with redirect_stdout(sys.stderr):
            rec, case_dir = _extract(args, case_id, events=emit)
    except KeyboardInterrupt:
        emit({'event': 'error', 'status': 'interrupted', 'error_type': 'KeyboardInterrupt',
              'message': 'Extraction interrupted'})
        return 130
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        emit({'event': 'error', 'status': 'failed', 'error_type': type(exc).__name__,
              'message': str(exc)})
        return 1
    emit({'event': 'result', 'status': 'complete', 'dataset_id': rec['dataset_id'],
          'case': rec['case'], 'n_frames': processed_frames, 'output': str(case_dir),
          'qc_status': rec['qc']['status']})
    return 0


def _cmd_preview(args):
    from . import preview

    cfg = load_config(args.config, base_dir=args.base_dir)
    if args.mask:
        cfg.boundary_mask = Path(args.mask).expanduser().resolve()
    rec, summary = preview.run_preview(args.raw, args.out, cfg, nframes=args.nframes)
    for frame in rec['frames']:
        print('%s: %d detections, %d invalid angles' %
              (frame['source_name'], frame['detections'], frame['angle_invalid']))
    print('summary: %s' % summary)
    return 0


def _cmd_mask(args):
    cfg = load_config(args.config, base_dir=args.base_dir)
    info, mask_path, overlay_path, json_path = boundary.propose_from_raw(
        args.raw, args.out, cfg, n_frames=args.frames, shape=args.shape,
        margin_px=args.margin_px, threshold=args.threshold,
        preview_frame=args.preview_frame, force=args.force,
        points=args.points)
    print('proposed: %s' % info['shape'])
    if info.get('method') == 'manual_polygon':
        print('manual:   %d boundary points, %d hole(s)'
              % (len(info.get('points_px', [])), len(info.get('holes_px', []))))
    if info.get('radius_px') is not None:
        print('center:   [%.2f, %.2f]' % tuple(info['center_px']))
        print('radius:   %.2f px (after %.2f px inward margin)'
              % (info['radius_px'], info['margin_px']))
        if info.get('ring_detected'):
            print('ring:     static/frozen ring detected; outer r=%.2f px, mask stops inside'
                  % info['outer_radius_px'])
        if info.get('frozen_disc_count'):
            print('frozen:   %d individual frozen disc(s) subtracted from the mask'
                  % info['frozen_disc_count'])
    print('mask:     %s' % mask_path)
    print('overlay:  %s' % overlay_path)
    print('meta:     %s' % json_path)
    print('inspect the overlay; if it covers the cell, use --mask %s' % mask_path)
    return 0


def _cmd_frame(args):
    """Export one normalized frame as PNG/JPEG for the manual mask editor."""
    cfg = load_config(args.config, base_dir=args.base_dir)
    files = X.files_for({'path': str(Path(args.raw).expanduser()),
                         'extensions': tuple(cfg.extensions)})
    if not files:
        raise FileNotFoundError('no frames found in %s' % args.raw)
    index = int(args.index)
    if index < 0:
        index += len(files)
    if index < 0 or index >= len(files):
        raise IndexError('frame index %s outside 0..%d' % (args.index, len(files) - 1))
    img = X.read_image(files[index], cfg.scale_levels)
    if args.max_size and max(img.shape) > args.max_size:
        scale = float(args.max_size) / max(img.shape)
        img = cv2.resize(img, None, fx=scale, fy=scale,
                         interpolation=cv2.INTER_AREA)
    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(out)
    print('frame:   %s  (%dx%d) -> %s' % (files[index].name, img.shape[1], img.shape[0], out))
    return 0



def _cmd_count(args):
    """Count the particles in one image and write a viewer bundle."""
    cfg = None
    if args.config:
        cfg = load_config(args.config, base_dir=args.base_dir)
    if not args.image:
        if args.mode or args.out or args.before or args.after or args.thresh is not None or args.passes:
            raise SystemExit('这些选项用于 --image；打开速查界面请直接运行 vibrotrack count。')
        from . import count_app
        return count_app.run(cfg=cfg, mask_path=args.mask, open_browser=not args.no_open)
    if args.mode is None and not cfg:
        raise SystemExit('请指定 --mode mono14 或 --mode bi12-14，或传入自定义 --config。')
    det, image, meta = count_mod.count_image(
        args.image, cfg=cfg, mask_path=args.mask, before=args.before,
        after=args.after, thresh=args.thresh, passes=args.passes, mode=args.mode)
    out = Path(args.out) if args.out else Path.cwd() / (Path(args.image).stem + '_count')
    html, frame, csv_path = count_mod.write_bundle(out, image, det, meta)
    print('mode:      %s' % meta['mode_label'])
    print('particles: %d (automatic; review before use)' % meta['n'])
    groups = meta['groups']
    if len(groups) > 1 or args.mode == 'bi12-14':
        from collections import Counter
        counts = Counter(row[3] for row in count_mod.grouped_particles(det, meta))
        for group in groups:
            print('  %s: %d' % (group['label'], counts[group['id']]))
        if counts[None]:
            print('  未分组: %d' % counts[None])
    if meta.get('radius_px'):
        print('radius:    %.2f px (median)' % meta['radius_px'])
    print('prior:     %s' % (', '.join(meta['neighbours']) if meta['neighbours']
                             else 'none (single frame)'))
    print('time:      %d ms' % meta['ms'])
    print('viewer:    %s' % html)
    print('frame:     %s' % frame)
    print('csv:       %s' % csv_path)
    print('overlay:   %s' % (out / 'overlay.png'))
    if args.open:
        import webbrowser
        webbrowser.open(html.resolve().as_uri())
    return 0

def _cmd_audit(args):
    """Flag triangle-void false centres on a finished case (report only)."""
    case_dir = Path(args.case_dir).expanduser().resolve()
    out_dir = Path(args.out).expanduser() if args.out else case_dir / 'audit'
    result = audit_mod.scan(case_dir, area_max=args.area_max, offset_max=args.offset_max,
                            conf_max=args.conf_max, min_frame=args.min_frame)
    audit_path, act_path, rec = audit_mod.write(case_dir, out_dir, result)
    s = rec['summary']
    print('case:   %s' % rec.get('case', ''))
    print('frames: %d, count %d/%d/%d' % (s['n_frames'], s['count_min'],
                                          int(s['count_median']), s['count_max']))
    print('voids:  %d false centre(s) in %d frame(s)' % (s['n_voids'], s['n_frames_with_a_void']))
    if s['void_frames']:
        print('        frames %s' % s['void_frames'][:20])
    print('audit:  %s' % audit_path)
    print('actions:%s  (feed to `vibrotrack curate`, then `refine --max-gap 80 --head-fill 60`)'
          % act_path)
    return 0


def _cmd_review(args):
    """Build a count-anomaly review queue without touching detector output."""
    cfg = load_config(args.config, base_dir=args.base_dir)
    raw = Path(args.raw).expanduser()
    files = X.files_for({'path': str(raw), 'extensions': tuple(cfg.extensions)})
    if not files:
        raise FileNotFoundError('no frames found in %s' % args.raw)
    case_dir = Path(args.case_dir).expanduser().resolve()
    out_dir = Path(args.out).expanduser()
    if out_dir.exists() and any(out_dir.iterdir()) and not args.force:
        raise FileExistsError('review output is not empty (use --force): %s' % out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = out_dir / 'frames'
    frames_dir.mkdir(parents=True, exist_ok=True)

    from .review_workflow import review_frames
    extra = review_frames(args.review_record, case_dir.name) if args.review_record else None
    queue, selected = review_mod.build_queue(
        case_dir, expected_count=args.expected_n, max_frames=args.max_frames, extra_frames=extra)
    if args.review_record:
        queue['review_record_sha256'] = review_mod._sha256(args.review_record)
    queue['source_chunks'] = [
        {'file': p.name, 'sha256': review_mod._sha256(p)}
        for p in review_mod._chunks(case_dir)]
    for item in queue['frames']:
        fi = int(item['frame'])
        if fi < 0 or fi >= len(files):
            raise IndexError('frame %d outside raw frame list 0..%d' % (fi, len(files) - 1))
        image = X.read_image(files[fi], cfg.scale_levels)
        image_name = 'frames/%s_frame%05d.png' % (case_dir.name, fi)
        Image.fromarray(image).save(out_dir / image_name)
        item['image'] = image_name
        item['image_shape'] = [int(image.shape[0]), int(image.shape[1])]
    review_mod.write_json(out_dir / 'review_queue.json', queue)
    print('case:     %s' % case_dir.name)
    print('frames:   %d flagged / %d total' % (len(queue['frames']), queue['count_stats']['n_frames']))
    print('expected: %d (mode); histogram %s' % (
        queue['expected_count'], queue['count_stats']['histogram']))
    print('queue:    %s' % (out_dir / 'review_queue.json'))
    print('images:   %s' % frames_dir)
    return 0


def _cmd_curate(args):
    """Apply a review action log to a separate curated copy."""
    loader = None
    if bool(args.raw) != bool(args.config):
        raise ValueError('--raw and --config must be supplied together for orientation estimation')
    if args.raw and args.config:
        cfg = load_config(args.config, base_dir=args.base_dir)
        raw = Path(args.raw).expanduser()
        files = X.files_for({'path': str(raw), 'extensions': tuple(cfg.extensions)})
        if not files:
            raise FileNotFoundError('no frames found in %s' % args.raw)

        def loader(frame):
            frame = int(frame)
            if frame < 0 or frame >= len(files):
                raise IndexError('frame %d outside raw frame list 0..%d' % (frame, len(files) - 1))
            return X.read_image(files[frame], cfg.scale_levels)

    rec = review_mod.apply_actions(
        args.case_dir, args.actions, args.out,
        tolerance=args.tolerance, force=args.force,
        image_loader=loader)
    n_angle = sum(1 for a in rec['applied']
                  if a['op'] == 'add' and a.get('angle_valid'))
    print('applied: %d; skipped: %d; manual angle estimated: %d' % (
        rec['n_applied'], rec['n_skipped'], n_angle))
    print('changes: %s' % rec['frame_changes'])
    print('review:  %s' % (Path(args.out).resolve() / 'review.json'))
    print('note:    %s' % rec['note'])
    return 0


def _cmd_relink(args):
    """Recompute trajectory identities on an existing curated case."""
    rec, seq_out = relink_mod.relink_case(
        args.case_dir, args.out, linker=args.linker, link_gap=args.link_gap,
        force=args.force)
    print('case:     %s' % rec['case'])
    print('frames:   %d; rows: %d; manual rows: %d' % (
        rec['n_frames'], rec['n_detections'], rec['n_manual_rows']))
    print('linker:   %s (gap %d)' % (rec['linker'], rec['link_gap']))
    print('tracks:   %d; linked rows: %d; gap rows: %d' % (
        rec['n_tracks'], rec['n_linked_rows'], rec['n_gap_rows']))
    print('out:      %s' % seq_out)
    print('relink:   %s' % (seq_out / 'relink.json'))
    return 0


def _cmd_refine(args):
    """Recover particles missing inside track gaps with a local fit."""
    rec, seq_out = refine_mod.refine_case(
        args.case_dir, args.out, args.raw, max_gap=args.max_gap, radius=args.radius,
        min_rays=args.min_rays, max_rmse=args.max_rmse, max_offset=args.max_offset,
        min_sep=args.min_sep, limit=args.limit, force=args.force, verbose=args.verbose,
        incremental=not args.full_relink, workers=args.workers,
        min_track_length=args.min_track_length, recover=args.recover,
        head_fill=args.head_fill, recover_rim_frames=args.recover_rim)
    print('case:      %s' % rec['case'])
    print('gaps:      %d; attempts: %d; recovered: %d; rejected: %d' % (
        rec['n_gaps'], rec['n_attempts'], rec['n_recovered'], rec['n_rejected']))
    if rec.get('recovery', {}).get('enabled'):
        recovery = rec['recovery']
        seeds = 'masked rim' if recovery['seed_method'] == 'masked_rim' else 'Hough'
        print('detector:  +%d rows from %s seeds' % (recovery['n_added'], seeds))
    print('rows:      %d (%s re-link, linker %s, gap %d)' % (
        rec['n_detections'], rec.get('link_mode', 'full'), rec['linker'], rec['link_gap']))
    print('tracks:    %d; gap rows: %d' % (rec['n_tracks'], rec['n_gap_rows']))
    print('out:       %s' % seq_out)
    print('refine:    %s' % (seq_out / 'refine.json'))
    return 0


def _cmd_plot(args):
    """Render selected raw frames with centres, radii and y-up theta ticks."""
    cfg = load_config(args.config, base_dir=args.base_dir)
    raw = Path(args.raw).expanduser()
    files = X.files_for({'path': str(raw), 'extensions': tuple(cfg.extensions)})
    if not files:
        raise FileNotFoundError('no frames found in %s' % args.raw)
    case_dir = Path(args.case_dir).expanduser().resolve()
    available = visualize.available_frame_ids(case_dir)
    if not available:
        raise FileNotFoundError('no chunk_*.npz in %s' % case_dir)
    if args.frames:
        wanted = []
        for token in str(args.frames).replace(';', ',').split(','):
            token = token.strip()
            if not token:
                continue
            fi = int(token)
            if fi < 0:
                fi += len(files)
            if fi < 0 or fi >= len(files):
                raise IndexError('frame %s outside 0..%d' % (token, len(files) - 1))
            if fi not in available:
                raise KeyError('frame %d is not present in %s' % (fi, case_dir))
            wanted.append(fi)
        if not wanted:
            raise ValueError('--frames did not contain an index')
    else:
        wanted = [available[0], available[len(available) // 2], available[-1]]
        # de-duplicate a one-frame case while preserving order
        wanted = list(dict.fromkeys(wanted))
    recs = visualize.load_frame_records(case_dir, wanted)
    out_dir = Path(args.out).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    for fi in wanted:
        rec = recs[fi]
        image = X.read_image(files[fi], cfg.scale_levels)
        label = '%s  frame %d  detected %d' % (
            case_dir.name, fi, len(rec.get('xy_px', [])))
        out = out_dir / ('%s_frame%05d_detections.jpg' % (case_dir.name, fi))
        visualize.render_frame(
            image,
            rec.get('xy_px', np.empty((0, 2), np.float32)),
            rec.get('radius_px', np.empty(0, np.float32)),
            rec.get('theta_rad', np.empty(0, np.float32)),
            out,
            center_valid=rec.get('center_valid'),
            angle_valid=rec.get('angle_valid'),
            max_size=args.max_size,
            label=label,
        )
        print('%s  (%d detections) -> %s' % (files[fi].name, len(rec.get('xy_px', [])), out))
    return 0


def _cmd_geometry(args):
    cfg = load_config(args.config, base_dir=args.base_dir)
    for key, value in (('fps', args.fps), ('px_per_mm', args.px_per_mm),
                       ('diameter_mm', args.diameter_mm)):
        if value is not None:
            setattr(cfg, key, value)
    case_dir = Path(args.case_dir).resolve()
    xy, counts, radii = _load_case_xy(case_dir, with_radius=True)
    radius_classes = None
    if radii is not None and len(radii):
        r_all = np.asarray(radii, float)
        classes = D2._radius_classes(r_all, None)
        if len(classes) > 1:
            lab = np.abs(r_all[:, None] - classes[None, :]).argmin(1)
            n_frames = max(1, len(counts))
            radius_classes = [[float(c), int(round((lab == k).sum() / n_frames))]
                              for k, c in enumerate(classes)]
    mask_path = Path(args.mask).resolve() if args.mask else cfg.boundary_mask
    seed = args.seed_centre or _seed_centre(xy, mask_path)
    n_particles = args.n_particles if args.n_particles is not None else cfg.nominal_n
    if n_particles is None:
        print('warning: no --n-particles and no particle.nominal_n in %s; '
              'geometry will omit n_particles and phi' % args.config, file=sys.stderr)
    rec = G.build(
        args.case_id or case_dir.name, xy, seed, mask_path=mask_path,
        px_per_mm=cfg.px_per_mm, fps=cfg.fps, radius_mm=cfg.radius_mm,
        n_particles=n_particles, n_detected_median=float(np.median(counts)),
        px_per_mm_source=cfg.calibration_source, radius_classes=radius_classes,
        wall_radius_px=args.wall_radius_px,
        container_radius_mm=args.container_radius_mm,
        container_radius_source=('explicit:--container-radius-mm'
                                 if args.container_radius_mm is not None else None),
    )
    out = Path(args.out) if args.out else case_dir / 'geometry.json'
    G.write(out, rec)
    print('geometry: %s' % out)
    print('  centre_px      %s' % (rec.get('center_px'),))
    print('  wall_radius_px %.2f  (%s)' % (rec['wall_radius_px'], rec['wall_radius_source']))
    print('  phi            %s  valid=%s' % (rec.get('phi'), rec.get('phi_valid')))
    if rec.get('phi_valid') is False:
        print('warning: the envelope fit failed; supply --wall-radius-px or '
              '--container-radius-mm, otherwise phi is not usable', file=sys.stderr)
    return 0


def _cmd_index(args):
    idx = batch_mod.build_index(args.batch_dir,
                                allow_missing_geometry=args.allow_missing_geometry)
    print('index: %d sequences, %d frames, %d rows -> %s'
          % (idx['n_sequences'], idx['total_frames'], idx['total_rows'],
             Path(args.batch_dir) / 'index.json'))
    return 0


def _print_accept(report):
    for r in report['sequences']:
        print('%s %-42s frames=%s center=%.4f angle=%.4f%s'
              % ('OK  ' if r['ok'] else 'FAIL', r['sequence'], r.get('frames_covered'),
                 r.get('center_valid_rate', 0.0), r.get('angle_valid_rate', 0.0),
                 '' if r['ok'] else '  <- ' + '; '.join(r['problems'])))
    print('%s: %d checked, %d failed'
          % ('ACCEPTED' if report['accepted'] else 'REJECTED',
             report['n_checked'], report['n_failed']))


def _cmd_accept(args):
    report = batch_mod.accept(args.batch_dir, min_center=args.min_center,
                              min_angle=args.min_angle)
    _print_accept(report)
    return 0 if report['accepted'] else 1


def _cmd_verify(args):
    root = Path(args.batch_dir).resolve()
    if (root / 'FROZEN.json').is_file():
        receipt = batch_mod.verify_frozen(root)
        if args.receipt:
            path = Path(args.receipt).resolve()
            if path.is_relative_to(root):
                raise ValueError('--receipt must be outside the frozen archive')
            with path.open('x', encoding='utf-8') as f:
                json.dump(receipt, f, indent=2)
                f.write('\n')
        print('VERIFY FROZEN OK: %d files, SHA-256 %s' % (receipt['n_files'], receipt['frozen_sha256']))
        return 0
    if args.receipt:
        raise ValueError('--receipt is only available when verifying a frozen archive')
    report, bad = batch_mod.verify(args.batch_dir, min_center=args.min_center, min_angle=args.min_angle)
    _print_accept(report)
    for seq, problem in bad:
        print('FAIL %s: %s' % (seq, problem))
    ok = report['accepted'] and not bad
    print('VERIFY %s' % ('OK' if ok else 'FAILED'))
    return 0 if ok else 1


def _cmd_archive(args):
    dest, frozen = batch_mod.archive(args.batch_dir, args.archive_root, force=args.force,
                                     level=args.level, review_manifest=args.review_manifest)
    print('archived: %s (%d files, %.1f MB)'
          % (dest, frozen['n_files'], frozen['total_bytes'] / 1e6))
    return 0


def build_parser():
    ap = argparse.ArgumentParser(
        prog='vibrotrack',
        description='Dense particle tracking for quasi-2D vibrated granular monolayers.')
    ap.add_argument('--version', action='version', version='%(prog)s ' + schema.package_version())
    sub = ap.add_subparsers(dest='command', required=True)

    p = sub.add_parser('extract', help='detect + link one case')
    p.add_argument('--raw', required=True, help='directory of TIFF frames')
    p.add_argument('--out', required=True, help='batch directory; products go to <out>/sequences/<case>/')
    p.add_argument('--config', required=True, help='apparatus YAML')
    p.add_argument('--base-dir', default=None, help='resolve relative config paths here (default: cwd)')
    p.add_argument('--mask', default=None, help='interior mask PNG; overrides boundary.mask in the config')
    p.add_argument('--case-id', default=None)
    p.add_argument('--nframes', type=int, default=None)
    p.add_argument('--workers', type=int, default=None)
    p.add_argument('--shard', type=int, default=None)
    p.add_argument('--prior-frames', type=int, default=None,
                   help='number of previous frames used as detector prior (default 5)')
    p.add_argument('--prior-mode', choices=['carry', 'warmup'], default=None,
                   help='legacy parallel warm-up (default), or opt into ordered detection history carry')
    p.add_argument('--shard-overlap', type=int, default=None,
                   help='frames re-detected at each boundary in warmup mode only (default 5)')
    p.add_argument('--detector', choices=['v1', 'v2'], default=None)
    p.add_argument('--linker', choices=['v1', 'v2'], default=None)
    p.add_argument('--wall-band', type=int, choices=[0, 1], default=None)
    p.add_argument('--wall-model', choices=['auto', 'geometry', 'empirical', 'off'], default=None)
    p.add_argument('--strict-io', action='store_true', default=None)
    p.add_argument('--no-link', action='store_true')
    p.add_argument('--limit-shards', type=int, default=0, help='pilot only: stop after N shards')
    p.add_argument('--fps', type=float, default=None)
    p.add_argument('--px-per-mm', type=float, default=None)
    p.add_argument('--diameter-mm', type=float, default=None)
    p.add_argument('--n-particles', type=int, default=None)
    p.add_argument('--dataset-id', default=None)
    p.add_argument('--project', default='')
    p.add_argument('--campaign', default='')
    p.add_argument('--acquired-at', default=None)
    p.add_argument('--operator', default=None)
    p.add_argument('--jsonl', action='store_true',
                   help='write extraction events as JSON lines to stdout; diagnostics go to stderr')
    p.set_defaults(func=_cmd_extract)

    p = sub.add_parser('preview', help='detect and render the first TIFF frames without linking')
    p.add_argument('--raw', required=True, help='directory of TIFF frames')
    p.add_argument('--out', required=True, help='new or empty directory for overlays and preview_summary.json')
    p.add_argument('--config', required=True, help='apparatus YAML')
    p.add_argument('--base-dir', default=None, help='resolve relative config paths here (default: cwd)')
    p.add_argument('--mask', default=None, help='interior mask PNG; overrides boundary.mask in the config')
    p.add_argument('--nframes', type=int, default=5, help='number of initial sorted frames (default: 5)')
    p.set_defaults(func=_cmd_preview)

    p = sub.add_parser('count', help='open the single-image bench tool, or count a file')
    p.add_argument('--image', help='one TIFF/PNG/JPEG frame; omit to start the local UI')
    p.add_argument('--mode', choices=tuple(count_mod.MODES), help='mono14 (14 mm) or bi12-14 (12 + 14 mm)')
    p.add_argument('--config', help='optional apparatus YAML for other camera levels or detector settings')
    p.add_argument('--base-dir', default=None)
    p.add_argument('--mask', default=None, help='interior mask PNG; default: none (whole frame)')
    p.add_argument('--before', type=int, default=0,
                   help='optional preceding frames used as prior seeds (default 0)')
    p.add_argument('--after', type=int, default=0)
    p.add_argument('--thresh', type=float, default=None,
                   help='template threshold; default from the config or the detector default')
    p.add_argument('--passes', type=int, default=None,
                   help='detector passes on the target frame (default 1)')
    p.add_argument('--out', default=None, help='output folder (default: ./<frame>_count)')
    opening = p.add_mutually_exclusive_group()
    opening.add_argument('--open', action='store_true', help='open the generated viewer with --image')
    opening.add_argument('--no-open', action='store_true', help='print the local UI address without opening it')
    p.set_defaults(func=_cmd_count)

    p = sub.add_parser('mask', help='propose a boundary mask from raw frames and write a confirmation overlay')
    p.add_argument('--raw', required=True, help='directory of TIFF frames')
    p.add_argument('--out', required=True, help='directory for interior_mask.png, mask_overlay.png, mask.json')
    p.add_argument('--config', required=True, help='apparatus YAML (image/extensions/scale levels)')
    p.add_argument('--base-dir', default=None)
    p.add_argument('--frames', type=int, default=12, help='number of frames sampled across the recording')
    p.add_argument('--shape', choices=['auto', 'circle', 'polygon', 'irregular'],
                   default='auto')
    p.add_argument('--points', default=None,
                   help='manual polygon JSON; bypasses automatic boundary fitting')
    p.add_argument('--margin-px', type=float, default=2.0)
    p.add_argument('--threshold', type=float, default=None, help='foreground threshold; default: Otsu')
    p.add_argument('--preview-frame', type=int, default=None, help='frame index used for the overlay')
    p.add_argument('--force', action='store_true', help='overwrite an existing proposal')
    p.set_defaults(func=_cmd_mask)

    p = sub.add_parser('frame', help='export one frame as PNG/JPEG for manual mask drawing')
    p.add_argument('--raw', required=True, help='directory of TIFF frames')
    p.add_argument('--config', required=True, help='apparatus YAML')
    p.add_argument('--base-dir', default=None)
    p.add_argument('--index', type=int, default=0, help='frame index; negative counts from the end')
    p.add_argument('--max-size', type=int, default=0, help='max output side in px; 0 = original (use original when exporting a mask)')
    p.add_argument('--out', required=True, help='output PNG/JPEG')
    p.set_defaults(func=_cmd_frame)

    p = sub.add_parser('review', help='build a review queue for frames with anomalous particle counts')
    p.add_argument('--raw', required=True, help='directory of TIFF frames')
    p.add_argument('--case-dir', required=True,
                   help='.../batch/sequences/<case> containing chunk_*.npz')
    p.add_argument('--config', required=True, help='apparatus YAML')
    p.add_argument('--base-dir', default=None)
    p.add_argument('--out', required=True, help='review directory (queue JSON + frames/)')
    p.add_argument('--expected-n', type=int, default=None,
                   help='expected particle count; default: run mode')
    p.add_argument('--max-frames', type=int, default=0,
                   help='optional cap on flagged frames (0 = all)')
    p.add_argument('--force', action='store_true', help='replace a non-empty output directory')
    p.add_argument('--review-record', default=None,
                   help='common review record; include explicit events even when counts agree')
    p.set_defaults(func=_cmd_review)

    p = sub.add_parser('audit', help='flag triangle-void false centres on a finished case')
    p.add_argument('--case-dir', required=True,
                   help='.../sequences/<case> containing chunk_*.npz')
    p.add_argument('--out', default=None,
                   help='report directory (default: <case>/audit)')
    p.add_argument('--area-max', type=float, default=None,
                   help='marker_area_px below this is void-like (default 145)')
    p.add_argument('--offset-max', type=float, default=None,
                   help='marker_offset_px below this is void-like (default 9)')
    p.add_argument('--conf-max', type=float, default=None,
                   help='confidence below this is void-like (default 0.40)')
    p.add_argument('--min-frame', type=int, default=0,
                   help='skip frames before this index (the start-up transient)')
    p.set_defaults(func=_cmd_audit)

    p = sub.add_parser('curate', help='apply review add/remove actions to a separate curated copy')
    p.add_argument('--case-dir', required=True)
    p.add_argument('--actions', required=True, help='review_actions.json from the editor')
    p.add_argument('--out', required=True, help='new curated case directory')
    p.add_argument('--tolerance', type=float, default=8.0,
                   help='max distance (px) for matching a removal or duplicate')
    p.add_argument('--raw', default=None,
                   help='optional raw frame directory; with --config, estimate manual orientations')
    p.add_argument('--config', default=None,
                   help='optional apparatus YAML for scaling raw frames')
    p.add_argument('--base-dir', default=None)
    p.add_argument('--force', action='store_true', help='replace a non-empty output directory')
    p.set_defaults(func=_cmd_curate)

    p = sub.add_parser('relink', help='recompute trajectories on an existing/curated case without re-detecting')
    p.add_argument('--case-dir', required=True,
                   help='.../sequences/<case> containing chunk_*.npz, or a batch with one case')
    p.add_argument('--out', required=True,
                   help='new batch root; products go to <out>/sequences/<case>/')
    p.add_argument('--linker', choices=['v1', 'v2'], default=None,
                   help='override run_config.json linker (default: v2)')
    p.add_argument('--link-gap', type=int, default=None,
                   help='override run_config.json gap (default: 5)')
    p.add_argument('--force', action='store_true', help='replace an existing output case')
    p.set_defaults(func=_cmd_relink)

    p = sub.add_parser('refine', help='recover particles missing inside track gaps with a local fit (no full re-detection)')
    p.add_argument('--case-dir', required=True,
                   help='.../sequences/<case> containing chunk_*.npz, or a batch with one case')
    p.add_argument('--raw', required=True, help='directory of TIFF frames')
    p.add_argument('--out', required=True,
                   help='new batch root; products go to <out>/sequences/<case>/')
    p.add_argument('--max-gap', type=int, default=None,
                   help='longest track hole to attempt, in frames (default: run_config link_gap)')
    p.add_argument('--radius', type=float, default=None,
                   help='particle radius in px (default: median radius of the case)')
    p.add_argument('--min-rays', type=int, default=None, help='minimum valid rays (default 14)')
    p.add_argument('--max-rmse', type=float, default=None, help='maximum edge rmse px (default 1.2)')
    p.add_argument('--max-offset', type=float, default=None,
                   help='maximum distance from the track prediction px (default 12)')
    p.add_argument('--min-sep', type=float, default=None,
                   help='reject a fit closer than this many radii to an existing centre (default 1.6)')
    p.add_argument('--limit', type=int, default=0, help='only attempt the first N gaps')
    p.add_argument('--workers', type=int, default=1,
                   help='parallel fitting processes; each frame is decoded once (default 1)')
    p.add_argument('--min-track-length', type=int, default=0,
                   help='drop identities shorter than this many frames before gap finding (0 = keep all)')
    spatial = p.add_mutually_exclusive_group()
    spatial.add_argument('--recover', action='store_true',
                         help='Hough seeds + local fit on all frames')
    spatial.add_argument('--recover-rim', type=int, nargs='+', default=(), metavar='FRAME',
                         help='try masked rim seeds on selected zero-based frames after track-based recovery')
    p.add_argument('--head-fill', type=int, default=0,
                   help='extend tracks backwards up to N frames from their first detection')
    p.add_argument('--verbose', action='store_true', help='print every attempt')
    p.add_argument('--full-relink', action='store_true',
                   help='explicitly request reference re-linking (currently always used for correctness)')
    p.add_argument('--force', action='store_true', help='replace an existing output case')
    p.set_defaults(func=_cmd_refine)

    p = sub.add_parser('plot', help='render raw frames with fitted particles and orientation ticks')
    p.add_argument('--raw', required=True, help='directory of TIFF frames')
    p.add_argument('--case-dir', required=True,
                   help='.../batch/sequences/<case> containing chunk_*.npz')
    p.add_argument('--config', required=True, help='apparatus YAML (extensions/scale levels)')
    p.add_argument('--base-dir', default=None)
    p.add_argument('--frames', default='',
                   help='comma-separated raw frame indices; default first/middle/last')
    p.add_argument('--out', required=True, help='output directory for overlay JPEGs')
    p.add_argument('--max-size', type=int, default=1200,
                   help='longest output side in px; 0 = native resolution')
    p.set_defaults(func=_cmd_plot)

    p = sub.add_parser('geometry', help='write geometry.json for a tracked case')
    p.add_argument('--case-dir', required=True)
    p.add_argument('--config', required=True)
    p.add_argument('--base-dir', default=None)
    p.add_argument('--case-id', default=None)
    p.add_argument('--seed-centre', type=_parse_centre, default=None,
                   help='x,y; default: mask centroid or median particle position')
    p.add_argument('--mask', default=None)
    p.add_argument('--n-particles', type=int, default=None, help='nominal N, not detections')
    p.add_argument('--fps', type=float, default=None)
    p.add_argument('--px-per-mm', type=float, default=None)
    p.add_argument('--diameter-mm', type=float, default=None)
    p.add_argument('--wall-radius-px', type=float, default=None,
                   help='explicit wall radius in px; overrides the particle envelope')
    p.add_argument('--container-radius-mm', type=float, default=None,
                   help='explicit container radius in mm; overrides the particle envelope')
    p.add_argument('--out', default=None)
    p.set_defaults(func=_cmd_geometry)

    p = sub.add_parser('index', help='assemble index.json for a batch')
    p.add_argument('--batch-dir', required=True)
    p.add_argument('--allow-missing-geometry', action='store_true',
                   help='index an exploratory batch that has no geometry.json yet; '
                        'accept and verify still refuse to pass it')
    p.set_defaults(func=_cmd_index)

    for name, func, text in (
        ('accept', _cmd_accept, 'run the admission gate'),
        ('verify', _cmd_verify, 'recheck a batch or independently read back a frozen archive'),
    ):
        p = sub.add_parser(name, help=text)
        p.add_argument('--batch-dir', required=True)
        p.add_argument('--min-center', type=float, default=None)
        p.add_argument('--min-angle', type=float, default=None)
        if name == 'verify':
            p.add_argument('--receipt', help='write a new readback receipt outside a frozen archive')
        p.set_defaults(func=func)

    p = sub.add_parser('archive', help='copy a batch to an immutable archive and write FROZEN.json')
    p.add_argument('--batch-dir', required=True)
    p.add_argument('--archive-root', required=True)
    p.add_argument('--level', choices=batch_mod.ARCHIVE_LEVELS, default='technical',
                   help='technical backup, operator-accepted tracking, or verified original-image truth')
    p.add_argument('--review-manifest', help='batch-local approval manifest for tracking or truth')
    p.add_argument('--force', action='store_true', help='replace a technical snapshot and keep its backup')
    p.set_defaults(func=_cmd_archive)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == '__main__':
    raise SystemExit(main())
