"""EAR1 diarization scorer using the track-specific full-WAV UEM.

Examples:
    python scripts/8.evaluation/evaluate_diarization_official_uem.py --self-test
    python scripts/8.evaluation/evaluate_diarization_official_uem.py --reference outputs/0.setup/rttm_correct/20260908-1_D1.rttm --hypothesis outputs/7.overlap_speaker_attribution/runs/nmesc/20260908-1_D1_overlap_attributed.rttm --audio "Train&Dev_v4-small/20260908-1/D1.WAV"

Reference RTTM is used for evaluation only. This script does not verify reference annotation corrections.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import soundfile as sf
from pyannote.core import Annotation, Segment, Timeline
from pyannote.metrics.diarization import DiarizationErrorRate


def read_rttm(path: Path) -> Annotation:
    result = None
    uri = None
    with path.open('r', encoding='utf-8-sig') as stream:
        for line_number, line in enumerate(stream, 1):
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            fields = line.split()
            if len(fields) != 10 or fields[0] != 'SPEAKER':
                raise ValueError(f'{path}:{line_number}: expected 10-column SPEAKER RTTM')
            if uri is None:
                uri = fields[1]
                result = Annotation(uri=uri)
            if fields[1] != uri:
                raise ValueError(f'{path}:{line_number}: mixed session IDs in one RTTM')
            try:
                start, duration = float(fields[3]), float(fields[4])
            except ValueError as exc:
                raise ValueError(f'{path}:{line_number}: invalid start or duration') from exc
            if not (math.isfinite(start) and math.isfinite(duration) and start >= 0 and duration > 0):
                raise ValueError(f'{path}:{line_number}: invalid time interval')
            speaker = fields[7]
            if not speaker:
                raise ValueError(f'{path}:{line_number}: empty speaker ID')
            result[Segment(start, start + duration), line_number] = speaker
    if result is None:
        raise ValueError(f'Empty RTTM: {path}')
    return result


def score(reference: Annotation, hypothesis: Annotation, audio_duration: float) -> dict:
    if reference.uri != hypothesis.uri:
        raise ValueError(f'Session ID mismatch: {reference.uri!r} vs {hypothesis.uri!r}')
    if not math.isfinite(audio_duration) or audio_duration <= 0:
        raise ValueError('Audio duration must be finite and positive')
    uem = Timeline([Segment(0.0, audio_duration)], uri=reference.uri)
    metric = DiarizationErrorRate(collar=0.0, skip_overlap=False)
    return metric(reference, hypothesis, uem=uem, detailed=True)


def make_annotation(entries: list[tuple[float, float, str]]) -> Annotation:
    annotation = Annotation(uri='synthetic')
    for index, (start, end, speaker) in enumerate(entries):
        annotation[Segment(start, end), index] = speaker
    return annotation


def self_test() -> None:
    cases = [
        ('perfect', [(0, 10, 'A')], [(0, 10, 'A')], 10, 0.0),
        ('speaker permutation', [(0, 10, 'A')], [(0, 10, 'B')], 10, 0.0),
        ('one speaker missed', [(0, 10, 'A'), (0, 10, 'B')], [(0, 10, 'A')], 10, 0.5),
        ('missed overlap', [(0, 10, 'A'), (5, 10, 'B')], [(0, 10, 'A')], 10, 1 / 3),
        ('false alarm', [(0, 10, 'A')], [(0, 10, 'A'), (10, 15, 'A')], 15, 0.5),
        ('clip beyond audio end', [(0, 10, 'A')], [(0, 10, 'A'), (10, 15, 'A')], 10, 0.0),
    ]
    for name, ref, hyp, duration, expected in cases:
        actual = score(make_annotation(ref), make_annotation(hyp), duration)['diarization error rate']
        if abs(actual - expected) > 1e-9:
            raise AssertionError(f'{name}: expected {expected:.6f}, got {actual:.6f}')
        print(f'PASS {name}: DER={actual * 100:.2f}%')
    print('All 6 synthetic DER tests passed.')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--hypothesis', type=Path)
    parser.add_argument('--audio', type=Path, help='Corresponding D1/R1 WAV, required for scoring')
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not (args.reference and args.hypothesis and args.audio):
        parser.error('Supply --reference, --hypothesis, and --audio (or --self-test)')
    info = sf.info(str(args.audio))
    if info.channels != 1:
        parser.error(f'Expected mono WAV, got {info.channels} channels: {args.audio}')
    duration = info.frames / info.samplerate
    result = score(read_rttm(args.reference), read_rttm(args.hypothesis), duration)
    print(f'Session: {args.reference.name}')
    print(f'Audio: {args.audio}, duration={duration:.6f}s')
    print('Scoring: zero collar; overlap included; UEM=full WAV [0, duration]')
    for key in ('total', 'false alarm', 'missed detection', 'confusion'):
        print(f'{key}: {result[key]:.6f} s')
    print(f"DER: {100 * result['diarization error rate']:.3f}%")


if __name__ == '__main__':
    main()
