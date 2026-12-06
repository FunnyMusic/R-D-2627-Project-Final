"""Extract TitaNet-Large embeddings from precomputed EAR1 class-1 window CSVs.

Run with the same environment used for scripts/run_titanet_baseline.py.
No RTTM / reference / speaker IDs are used during extraction.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def read_windows(path: Path, minimum: float):
    with path.open(newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        needed = {'recording', 'start_sec', 'end_sec', 'state'}
        if not needed.issubset(reader.fieldnames or []):
            raise ValueError(f'Missing columns: {sorted(needed - set(reader.fieldnames or []))}')
        rows = []
        for num, row in enumerate(reader, 2):
            if row['state'].strip() != '1':
                continue
            a, b = float(row['start_sec']), float(row['end_sec'])
            if not np.isfinite(a) or not np.isfinite(b) or b <= a or a < 0:
                raise ValueError(f'Invalid timestamps on CSV line {num}')
            if b - a + 1e-7 >= minimum:
                rows.append((row['recording'].strip(), a, b))
    return rows


def wav_path(root: Path, recording: str, data_dir: Path = Path('Train&Dev_v4-small')):
    # Recording convention: 20260908-1_D1 / 20260908-1_R1.
    session, sep, channel = recording.rpartition('_')
    if not sep or channel not in {'D1', 'R1'} or not session:
        raise ValueError(f'Unexpected recording ID: {recording}')
    folder = data_dir if data_dir.is_absolute() else root / data_dir
    folder = folder / session
    names = ['D1.WAV', 'D1.wav'] if channel == 'D1' else ['R1.wav', 'R1.WAV']
    for name in names:
        p = folder / name
        if p.is_file():
            return p
    raise FileNotFoundError(f'Audio not found under {folder}')


def resolve_device(requested):
    import torch
    if requested == 'cpu':
        return torch.device('cpu')
    if requested == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA was requested but no CUDA device is available')
        return torch.device('cuda')
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--windows', type=Path, required=True)
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--data-dir', type=Path, default=Path('Train&Dev_v4-small'))
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--min-seconds', type=float, default=0.5)
    parser.add_argument('--model-name', default='titanet_large')
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    args = parser.parse_args()
    if args.min_seconds <= 0:
        parser.error('--min-seconds must be positive')
    rows = read_windows(args.windows, args.min_seconds)
    if not rows:
        raise ValueError('No eligible class-1 windows')
    recordings = {r[0] for r in rows}
    if len(recordings) != 1:
        raise ValueError('Process one recording per invocation for consistent metadata')
    recording = next(iter(recordings))
    audio_path = wav_path(args.root, recording, args.data_dir)
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    from nemo.collections.asr.models import EncDecSpeakerLabelModel
    import torch
    import soundfile as sf
    import librosa

    device = resolve_device(args.device)
    device_name = torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU'
    print(f'Using inference device: {device} ({device_name})')

    print(f'Audio: {audio_path}')
    print(f'Eligible class-1 windows: {len(rows)}')
    model = EncDecSpeakerLabelModel.from_pretrained(model_name=args.model_name, map_location=device)
    model.to(device)
    model.eval()
    embeds, metadata = [], []
    with sf.SoundFile(str(audio_path)) as wav:
        sr = wav.samplerate
        if wav.channels != 1:
            raise ValueError(f'Expected mono audio, got {wav.channels} channels')
        total = len(wav)
        for index, (_, start, end) in enumerate(rows):
            i = max(0, min(total, round(start * sr)))
            j = max(0, min(total, round(end * sr)))
            if j <= i:
                raise ValueError(f'Window out of range: {start}-{end}')
            wav.seek(i)
            audio = wav.read(j - i, dtype='float32')
            if sr != 16000:
                audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
            signal = torch.from_numpy(np.ascontiguousarray(audio)).unsqueeze(0).to(device)
            length = torch.tensor([signal.shape[1]], dtype=torch.long, device=device)
            with torch.inference_mode():
                _, embedding = model(input_signal=signal, input_signal_length=length)
            vector = embedding.detach().cpu().numpy().reshape(-1)
            if vector.shape != (192,) or not np.isfinite(vector).all():
                raise ValueError(f'Invalid TitaNet embedding at {start}-{end}')
            embeds.append(vector.astype(np.float32))
            metadata.append({'embedding_index': index, 'recording': recording,
                             'start_sec': f'{start:.6f}', 'end_sec': f'{end:.6f}',
                             'duration_sec': f'{end-start:.6f}', 'state': 1})
            if (index + 1) % 50 == 0 or index + 1 == len(rows):
                print(f'Embedded {index + 1}/{len(rows)}')
    array = np.stack(embeds)
    np.save(out_dir / 'embeddings.npy', array)
    with (out_dir / 'windows.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(metadata[0]))
        writer.writeheader()
        writer.writerows(metadata)
    manifest = {'recording': recording, 'audio': str(audio_path),
                'window_csv': str(args.windows),
                'window_csv_sha256': hashlib.sha256(args.windows.read_bytes()).hexdigest(),
                'model': args.model_name, 'min_seconds': args.min_seconds,
                'embedding_count': len(array), 'embedding_dimensions': array.shape[1],
                'sample_rate_model': 16000,
                'reference_rttm_used': False}
    (out_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print(f'Saved embeddings: {array.shape} -> {out_dir}')


if __name__ == '__main__':
    main()
