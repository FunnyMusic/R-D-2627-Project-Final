
import argparse
import json
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
from nemo.collections.asr.models import EncDecSpeakerLabelModel


def find_audio(session: str, channel: str, root: Path) -> Path:
    folder = root / 'Train&Dev' / session
    if not folder.is_dir():
        raise FileNotFoundError(f'Session directory missing: {folder}. Use --wav to provide the WAV path.')
    all_wavs = list(folder.rglob('*.wav')) + list(folder.rglob('*.WAV'))
    matches = [p for p in all_wavs if p.stem.upper() == channel.upper()]
    if not matches:
        matches = [p for p in all_wavs if p.stem.upper().startswith(channel.upper() + '_') or p.stem.upper().endswith('_' + channel.upper())]
    if len(matches) != 1:
        sample = '\n'.join('  ' + str(p) for p in all_wavs[:12])
        raise ValueError(f'Expected one {channel} WAV under {folder}, found {len(matches)}. '
                         f'Use --wav with the exact file path. Sample WAVs:\n{sample}')
    return matches[0]


def load_vad(path: Path) -> list[tuple[float, float]]:
    if not path.is_file():
        raise FileNotFoundError(f'VAD file missing: {path}')
    intervals = []
    for line_no, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        values = line.split()
        if len(values) != 2:
            raise ValueError(f'Expected start end on {path}:{line_no}, got: {line!r}')
        start, end = map(float, values)
        if not np.isfinite([start, end]).all() or start < 0 or end <= start:
            raise ValueError(f'Invalid VAD region at {path}:{line_no}: {line}')
        intervals.append((start, end))
    return intervals


def pick_window(intervals: list[tuple[float, float]], max_duration: float, min_duration: float, recording_duration: float):
    for start, end in intervals:
        end = min(end, recording_duration)
        if end - start >= min_duration:
            return start, min(end, start + max_duration)
    raise ValueError(f'No VAD region at least {min_duration}s lies inside WAV duration {recording_duration:.2f}s.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', default='20260924-5')
    parser.add_argument('--channel', choices=['D1', 'R1'], default='D1')
    parser.add_argument('--wav', type=Path, help='Exact WAV path if automatic discovery fails')
    parser.add_argument('--vad', type=Path, help='Exact VAD path (otherwise outputs/0.setup/vad/<session>_<channel>.vad)')
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--duration', type=float, default=3.0, help='Maximum speech-window duration (seconds)')
    parser.add_argument('--min-duration', type=float, default=2.0)
    args = parser.parse_args()
    if args.duration < args.min_duration or args.min_duration <= 0:
        parser.error('--duration must be >= --min-duration > 0')
    wav = args.wav if args.wav else find_audio(args.session, args.channel, args.root)
    vad = args.vad if args.vad else args.root / 'outputs' / '0.setup' / 'vad' / f'{args.session}_{args.channel}.vad'
    wav = wav.resolve()
    regions = load_vad(vad)
    with sf.SoundFile(str(wav)) as f:
        if f.channels != 1:
            raise ValueError(f'Expected mono {args.channel} audio, found {f.channels} channels: {wav}')
        sr = f.samplerate
        duration = len(f) / sr
        start, end = pick_window(regions, args.duration, args.min_duration, duration)
        start_frame, end_frame = round(start * sr), round(end * sr)
        f.seek(start_frame)
        audio = f.read(end_frame - start_frame, dtype='float32', always_2d=False)
    if audio.size == 0 or not np.isfinite(audio).all():
        raise ValueError('Read empty or non-finite audio')
    if sr != 16000:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
    audio = np.ascontiguousarray(audio, dtype=np.float32)
    rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
    print(f'WAV: {wav}')
    print(f'VAD: {vad}')
    print(f'Selected speech window: {start:.3f}–{end:.3f}s')
    print(f'Sample rate: {sr} -> 16000 Hz; samples: {len(audio)}; RMS: {rms:.6g}')
    if rms < 1e-7:
        raise ValueError('Selected speech window appears silent; inspect the VAD/audio timebase.')

    model = EncDecSpeakerLabelModel.from_pretrained(model_name='titanet_large', map_location='cpu')
    model.eval()
    signal = torch.from_numpy(audio).unsqueeze(0)
    length = torch.tensor([signal.shape[1]], dtype=torch.int64)
    with torch.inference_mode():
        _, emb = model(input_signal=signal, input_signal_length=length)
    if emb is None or emb.ndim != 2 or emb.shape[0] != 1:
        raise ValueError(f'Unexpected embedding shape: {None if emb is None else tuple(emb.shape)}')
    embedding = emb[0].detach().cpu().numpy()
    if not np.isfinite(embedding).all() or np.linalg.norm(embedding) == 0:
        raise ValueError('Embedding contains NaN/Inf or zero norm')
    out_dir = args.root / 'outputs' / '4.titanet_embedding' / 'smoke_test'
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = f'{args.session}_{args.channel}'
    npy_path = out_dir / f'{prefix}.npy'
    np.save(npy_path, embedding)
    metadata = {'session': args.session, 'channel': args.channel, 'wav_path': str(wav),
                'vad_path': str(vad), 'start_seconds': start, 'end_seconds': end,
                'input_sample_rate': sr, 'model_sample_rate': 16000,
                'embedding_dimensions': int(embedding.shape[0]), 'rms': rms,
                'embedding_norm': float(np.linalg.norm(embedding))}
    (out_dir / f'{prefix}.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(f'Embedding shape: {tuple(emb.shape)}')
    print(f'Embedding norm: {metadata["embedding_norm"]:.6f}')
    print(f'Embedding finite: {bool(np.isfinite(embedding).all())}')
    print(f'PASS: embedding saved to {npy_path}')
    print('Note: This is only a single-window smoke test, not diarization or DER evaluation.')


if __name__ == '__main__':
    main()