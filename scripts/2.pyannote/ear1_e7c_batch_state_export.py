"""EAR1 E7C: export predicted 0/1/2 states for all active D1/R1 recordings.

0 = non-speech by supplied VAD (currently RTTM-derived oracle proxy)
1 = VAD speech with overlap score below threshold
2 = VAD speech with overlap score >= threshold (two or MORE speakers)

No RTTM/reference speaker identities are read. Existing valid pyannote scores are
reused, otherwise pretrained pyannote inference runs once per recording.

Run from EAR1 project root with .venv-overlap Python.
"""
from __future__ import annotations
import argparse
import csv
import gzip
import json
import math
import os
import re
import tempfile
import time
import wave
from pathlib import Path

import numpy as np
import torch

STEP = 0.01
EXCLUDED = '20260916-5'


def split_sessions(path: Path, data_dir: Path):
    if not path.is_file():
        raise FileNotFoundError(path)
    train, dev = [], []
    group = None
    for lineno, line in enumerate(path.read_text(encoding='utf-8-sig', errors='replace').splitlines(), 1):
        s = line.strip()
        if s.startswith('Train Set') or s.startswith('Test Set'):
            group = train
        elif s.startswith('Dev Set'):
            group = dev
        elif re.fullmatch(r'\d{8}-\d+', s):
            if group is None:
                raise ValueError(f'{path}:{lineno}: session outside Train/Dev section')
            group.append(s)
    if not train or not dev or len(set(train + dev)) != len(train + dev):
        raise ValueError(f'Empty split or repeated session IDs: {path}')
    if EXCLUDED in train + dev:
        raise ValueError(f'Excluded session {EXCLUDED} appears in {path}')
    missing = [s for s in train + dev if not (data_dir / s).is_dir()]
    if missing:
        raise FileNotFoundError(f'Missing session directories: {missing}')
    return train, dev


def metadata_path(path: Path, root: Path) -> str:
    """Keep repository-local paths relative; allow external datasets."""
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path.absolute())


def write_csv_atomic(path: Path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix='.tmp_', suffix='.csv', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=columns)
            w.writeheader()
            w.writerows(rows)
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def save_npz_atomic(path: Path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix='.tmp_', suffix='.npz', dir=path.parent)
    os.close(fd)
    try:
        np.savez_compressed(name, **arrays)
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def segments(states, duration):
    edges = np.r_[0, np.flatnonzero(np.diff(states)) + 1, len(states)]
    result = []
    for a, b in zip(edges[:-1], edges[1:]):
        start, end = float(a * STEP), float(min(b * STEP, duration))
        if end <= start:
            continue
        result.append({'start_seconds': f'{start:.3f}', 'end_seconds': f'{end:.3f}',
                       'duration_seconds': f'{end-start:.3f}', 'state': int(states[a])})
    return result


def verify_regions(regions, duration):
    if not regions or abs(float(regions[0]['start_seconds'])) > 1e-8:
        raise ValueError('Region timeline does not begin at zero')
    last = 0.0
    for r in regions:
        a, b = float(r['start_seconds']), float(r['end_seconds'])
        if abs(a-last) > 1e-6 or b <= a or int(r['state']) not in (0,1,2):
            raise ValueError(f'Gap, overlap, or invalid region: {r}')
        last = b
    if abs(last-duration) > 0.0011:
        raise ValueError(f'Region timeline ends at {last}, expected {duration}')


def mask_from_vad(path: Path, n: int):
    # Reuse the EAR1 VAD parser and its established 10-ms mapping.
    from ear1_overlap_threshold_sweep import read_vad, to_mask
    vad = np.asarray(to_mask(read_vad(path), n, STEP), dtype=bool)
    if vad.shape != (n,):
        raise ValueError(f'Unexpected VAD shape {vad.shape} in {path}')
    return vad


def validated_scores(path, times, vad):
    try:
        with np.load(path, allow_pickle=False) as data:
            if 'time_seconds' not in data or 'overlap_score' not in data:
                return None
            stored_times = np.asarray(data['time_seconds'], dtype=np.float64)
            values = np.asarray(data['overlap_score'], dtype=np.float32)
            if values.shape != times.shape or stored_times.shape != times.shape:
                return None
            if not np.allclose(stored_times, times, rtol=0, atol=2e-4):
                return None
            if not np.isfinite(values).all() or np.any(values < 0) or np.any(values > 1):
                return None
            if 'vad' in data and not np.array_equal(np.asarray(data['vad'], dtype=bool), vad):
                return None
            # Do not read reference_active_speakers even when present in legacy caches.
            return values
    except (OSError, ValueError, KeyError, EOFError):
        return None


def generate_scores(model, audio, times, device):
    from ear1_e6e_compare import infer
    return np.asarray(infer(model, audio, times, device), dtype=np.float32)


def resolve_device(requested):
    import torch
    if requested == 'cpu':
        return torch.device('cpu')
    if requested == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA was requested but no CUDA device is available')
        return torch.device('cuda')
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def write_frames_gz(path, times, vad, scores, states, duration):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, 'wt', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['start_seconds', 'end_seconds', 'vad_speech', 'overlap_score', 'state'])
        for i, state in enumerate(states):
            writer.writerow([f'{i*STEP:.3f}', f'{min((i+1)*STEP,duration):.3f}',
                             int(vad[i]), f'{float(scores[i]):.7f}', int(state)])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', default='.')
    ap.add_argument('--data-dir', default='Train&Dev_v4-small')
    ap.add_argument('--split-file', default='split_tr55_dev7.lst')
    ap.add_argument('--channels', nargs='+', choices=['D1','R1'], default=['D1','R1'])
    ap.add_argument('--sessions', nargs='+', help='Optional subset of active split for smoke tests')
    ap.add_argument('--threshold', type=float, default=0.01)
    ap.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    ap.add_argument('--model', default='models/pyannote-segmentation-3.0/pytorch_model.bin')
    ap.add_argument('--output-dir', default='outputs/2.pyannote/speech_states/E7C')
    ap.add_argument('--reuse-only', action='store_true', help='Do not run inference; require matching cached scores')
    ap.add_argument('--frame-csv', action='store_true', help='Also write large per-frame .csv.gz files')
    ap.add_argument('--overwrite', action='store_true', help='Regenerate state outputs; reuse valid score caches')
    args = ap.parse_args()
    if not 0 <= args.threshold <= 1:
        ap.error('Threshold must be between 0 and 1')
    device = resolve_device(args.device)
    device_name = torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU'
    print(f'Using inference device: {device} ({device_name})', flush=True)
    root = Path(args.root).resolve()
    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = root / data_dir
    train, dev = split_sessions(root / args.split_file, data_dir)
    active = train + dev
    if args.sessions:
        unknown = sorted(set(args.sessions) - set(active))
        if unknown:
            ap.error(f'Session IDs excluded or not in corrected split: {unknown}')
        sessions = list(dict.fromkeys(args.sessions))
    else:
        sessions = active
    targets = [(s, ch) for s in sessions for ch in args.channels]
    out = root / args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    score_dir = out / 'scores'
    score_dir.mkdir(exist_ok=True)
    model = None
    rows = []
    failures = []
    print(f'Selected sessions: {len(train)} train/test + {len(dev)} dev, {EXCLUDED} excluded.', flush=True)
    print(f'Targets: {len(targets)} recordings; threshold={args.threshold:g}; frame={STEP:g}s', flush=True)
    print('Input VAD is annotation-derived oracle proxy; no RTTM read for predictions.', flush=True)
    for index, (session, ch) in enumerate(targets, 1):
        tag = f'{session}_{ch}'
        print(f'[{index}/{len(targets)}] {tag}', flush=True)
        started = time.monotonic()
        try:
            audio = data_dir / session / f'{ch}.WAV'
            if not audio.is_file():
                audio = data_dir / session / f'{ch}.wav'
            vad_path = root / 'outputs' / '0.setup' / 'vad' / f'{tag}.vad'
            if not vad_path.is_file():
                vad_path = vad_path.with_suffix('.dav')
            if not audio.is_file() or not vad_path.is_file():
                raise FileNotFoundError(f'Audio or VAD missing: {audio} / {vad_path}')
            with wave.open(str(audio), 'rb') as wf:
                duration = wf.getnframes() / wf.getframerate()
            if duration <= 0:
                raise ValueError('Empty audio')
            n = math.ceil(duration / STEP)
            times = (np.arange(n, dtype=np.float64) + .5) * STEP
            vad = mask_from_vad(vad_path, n)
            prefix = out / 'recordings' / tag
            label_path = Path(str(prefix) + '_states.npz')
            region_path = Path(str(prefix) + '_regions.csv')
            meta_path = Path(str(prefix) + '_metadata.json')
            cached_score = score_dir / f'{tag}_pretrained_overlap_scores.npz'
            candidates = [cached_score,
                          root / 'outputs/2.pyannote/E7B/scores' / f'{tag}_pretrained_overlap_scores.npz',
                          root / 'outputs/2.pyannote/E6E_comparison' / f'{tag}_pretrained_overlap_scores.npz']
            source, scores = None, None
            for candidate in candidates:
                if candidate.is_file():
                    scores = validated_scores(candidate, times, vad)
                    if scores is not None:
                        source = candidate
                        break
            if scores is None:
                if args.reuse_only:
                    raise FileNotFoundError(f'No valid cached scores for {tag}')
                if model is None:
                    from pyannote.audio import Model
                    from pyannote.audio.core.task import Specifications, Problem, Resolution
                    torch.serialization.add_safe_globals([
                        torch.torch_version.TorchVersion, Specifications, Problem, Resolution])
                    model_path = root / args.model
                    if not model_path.is_file():
                        raise FileNotFoundError(model_path)
                    model = Model.from_pretrained(str(model_path)).to(device)
                    model.eval()
                print('  Performing pretrained pyannote inference...', flush=True)
                scores = generate_scores(model, audio, times, device)
                if scores.shape != (n,) or not np.isfinite(scores).all():
                    raise ValueError('Inference produced invalid score array')
                save_npz_atomic(cached_score, time_seconds=times.astype(np.float32),
                                overlap_score=scores, vad=vad.astype(np.uint8))
                source = cached_score
            else:
                print(f'  Reusing scores: {source}', flush=True)
            states = np.where(~vad, 0, np.where(scores >= args.threshold, 2, 1)).astype(np.uint8)
            regions = segments(states, duration)
            verify_regions(regions, duration)
            if not np.array_equal(states == 0, ~vad):
                raise ValueError('Unexpected mismatch between 0 state and VAD silence')
            duration_by_class = {k: sum(float(r['duration_seconds']) for r in regions if r['state'] == k)
                                 for k in (0, 1, 2)}
            if abs(sum(duration_by_class.values()) - duration) > .002:
                raise ValueError('Class durations fail audio coverage')
            save_npz_atomic(label_path, time_seconds=times.astype(np.float32),
                            state=states, vad=vad.astype(np.uint8), overlap_score=scores)
            write_csv_atomic(region_path,
                             ['start_seconds','end_seconds','duration_seconds','state'], regions)
            metadata = {'session':session, 'channel':ch, 'split':'train' if session in train else 'development',
                        'audio':metadata_path(audio, root), 'vad':metadata_path(vad_path, root),
                        'vad_kind':'annotation-derived oracle proxy', 'model':'pyannote-segmentation-3.0 pretrained',
                        'model_checkpoint':args.model, 'threshold':args.threshold, 'frame_seconds':STEP,
                        'score_source':str(source), 'duration_seconds':duration,
                        'region_count':len(regions), 'class_definition':{'0':'no speech','1':'one speaker', '2':'two or more speakers'}}
            meta_path.parent.mkdir(parents=True, exist_ok=True)
            meta_path.write_text(json.dumps(metadata, indent=2), encoding='utf-8')
            if args.frame_csv:
                write_frames_gz(Path(str(prefix)+'_frames.csv.gz'), times, vad, scores, states, duration)
            row = {'session':session,'channel':ch,'split':metadata['split'],'status':'ok',
                   'duration_seconds':f'{duration:.3f}', 'regions':len(regions),
                   'class_0_seconds':f'{duration_by_class[0]:.3f}',
                   'class_1_seconds':f'{duration_by_class[1]:.3f}',
                   'class_2_seconds':f'{duration_by_class[2]:.3f}',
                   'score_cache':str(source),'elapsed_seconds':f'{time.monotonic()-started:.1f}'}
            rows.append(row)
            print(f"  PASS: regions={len(regions)}, 0={duration_by_class[0]:.1f}s, 1={duration_by_class[1]:.1f}s, 2={duration_by_class[2]:.1f}s", flush=True)
        except Exception as exc:
            failures.append((tag,str(exc)))
            print(f'  FAILED: {type(exc).__name__}: {exc}', flush=True)
        write_csv_atomic(out / 'batch_summary.csv',
                         ['session','channel','split','status','duration_seconds','regions',
                          'class_0_seconds','class_1_seconds','class_2_seconds','score_cache','elapsed_seconds'], rows)
        write_csv_atomic(out / 'failed_recordings.csv', ['recording','error'],
                         [{'recording':name, 'error':reason} for name,reason in failures])
    print(f'\nComplete: {len(rows)}/{len(targets)} passed, {len(failures)} failed.', flush=True)
    print('Summary:', out/'batch_summary.csv', flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
