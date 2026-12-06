"""Prepare speech-only VAD proxies from EAR1 reference RTTM annotations.

This is an annotation-derived DEVELOPMENT proxy, not the organizer's oracle VAD.
It contains no speaker IDs or speaker-count information.

From the project root:
    python scripts/prepare_oracle_vad.py --self-test
    python scripts/prepare_oracle_vad.py --session 20260924-5
    python scripts/prepare_oracle_vad.py
    python scripts/prepare_oracle_vad.py --source D1

Input:  outputs/0.setup/rttm_correct/<session>_D1.rttm and <session>_R1.rttm
Output: outputs/0.setup/vad/<session>_<source>.vad (start_sec end_sec, six decimals)
    outputs/0.setup/vad/vad_validation_report.csv
"""
from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

EPS = 1e-6  # RTTM inputs have six decimal places.


def read_rttm(path: Path) -> list[tuple[float, float]]:
    """Parse speaker activity. Speaker identities deliberately not retained."""
    intervals = []
    for lineno, line in enumerate(path.read_text(encoding='utf-8-sig').splitlines(), 1):
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        fields = line.split()
        if len(fields) != 10 or fields[0] != 'SPEAKER':
            raise ValueError(f'{path}:{lineno}: invalid SPEAKER RTTM row')
        if fields[1] != path.name.rsplit('_', 1)[0]:
            raise ValueError(f'{path}:{lineno}: session ID does not match filename')
        try:
            start, duration = float(fields[3]), float(fields[4])
        except ValueError as exc:
            raise ValueError(f'{path}:{lineno}: nonnumeric timestamp') from exc
        if not math.isfinite(start) or not math.isfinite(duration) or start < 0 or duration <= 0:
            raise ValueError(f'{path}:{lineno}: invalid start/duration')
        intervals.append((start, start + duration))
    if not intervals:
        raise ValueError(f'{path}: no speaker intervals found')
    return intervals


def merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Union all speech intervals, including overlaps and touching boundaries."""
    if not intervals:
        return []
    ordered = sorted(intervals)
    merged = [list(ordered[0])]
    for start, end in ordered[1:]:
        if start <= merged[-1][1] + EPS:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(a, b) for a, b in merged]


def independent_union_duration(intervals: list[tuple[float, float]]) -> float:
    """Validate union duration using a separate sweep-line implementation."""
    events = defaultdict(int)
    for start, end in intervals:
        events[start] += 1
        events[end] -= 1
    active, prev, total = 0, None, 0.0
    for t in sorted(events):
        if prev is not None and active > 0:
            total += t - prev
        active += events[t]
        if active < 0:
            raise ValueError('Invalid negative speaker activity')
        prev = t
    if active:
        raise ValueError('Unclosed speaker activity')
    return total


def write_vad(path: Path, intervals: list[tuple[float, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='\n') as f:
        for start, end in intervals:
            f.write(f'{start:.6f} {end:.6f}\n')


def read_vad(path: Path) -> list[tuple[float, float]]:
    intervals = []
    last_end = -math.inf
    for lineno, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        parts = line.split()
        if len(parts) != 2:
            raise ValueError(f'{path}:{lineno}: expected two columns')
        start, end = map(float, parts)
        if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
            raise ValueError(f'{path}:{lineno}: invalid interval')
        if start <= last_end + EPS:
            raise ValueError(f'{path}:{lineno}: VAD segments are overlapping or touching')
        intervals.append((start, end))
        last_end = end
    return intervals


def process(path: Path, output_dir: Path) -> dict:
    parts = path.stem.rsplit('_', 1)
    if len(parts) != 2 or parts[1] not in ('D1', 'R1'):
        raise ValueError(f'Unexpected RTTM filename: {path.name}')
    session, source = parts
    intervals = read_rttm(path)
    merged = merge_intervals(intervals)
    expected_duration = independent_union_duration(intervals)
    union_duration = sum(b-a for a, b in merged)
    if not math.isclose(union_duration, expected_duration, rel_tol=0, abs_tol=1e-4):
        raise ValueError(f'Union mismatch: {union_duration:.6f} vs {expected_duration:.6f}')
    destination = output_dir / f'{session}_{source}.vad'
    write_vad(destination, merged)
    decoded = read_vad(destination)
    if len(decoded) != len(merged) or any(
        abs(a-c) > 1.1e-6 or abs(b-d) > 1.1e-6
        for (a,b),(c,d) in zip(merged,decoded)
    ):
        raise ValueError('VAD round-trip failed')
    return {'session': session, 'source': source, 'rttm_intervals': len(intervals),
            'vad_intervals': len(merged), 'speech_union_sec': f'{union_duration:.6f}',
            'validation': 'PASS', 'error': '', 'input': str(path), 'output': str(destination)}


def self_test() -> None:
    from tempfile import TemporaryDirectory
    def check(inp, expected):
        assert merge_intervals(inp) == expected
        assert abs(sum(b-a for a,b in expected)-independent_union_duration(inp)) < 1e-8
    check([(5,9),(7,12),(15,18)], [(5,12),(15,18)])
    check([(2,3),(3,4),(1,2)], [(1,4)])
    check([(0,4),(1,2),(2,3)], [(0,4)])
    check([(5,6),(1,2)], [(1,2),(5,6)])
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        rttm = folder/'test_D1.rttm'
        rttm.write_text('SPEAKER test 1 5.000000 4.000000 <NA> <NA> A <NA> <NA>\n'
                        'SPEAKER test 1 7.000000 5.000000 <NA> <NA> B <NA> <NA>\n'
                        'SPEAKER test 1 15.000000 3.000000 <NA> <NA> C <NA> <NA>\n', encoding='utf-8')
        result = process(rttm, folder/'vad')
        assert result['validation'] == 'PASS'
        assert result['vad_intervals'] == 2
        assert abs(float(result['speech_union_sec'])-10) < 1e-8
        assert (folder/'vad'/'test_D1.vad').read_text() == '5.000000 12.000000\n15.000000 18.000000\n'
    print('All 5 synthetic VAD tests passed.')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input-dir', type=Path, default=Path('outputs/0.setup/rttm_correct'))
    parser.add_argument('--output-dir', type=Path, default=Path('outputs/0.setup/vad'))
    parser.add_argument('--session', help='One session ID, e.g. 20260924-5; otherwise all')
    parser.add_argument('--source', choices=('D1','R1','both'), default='both')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    sources = ('D1','R1') if args.source == 'both' else (args.source,)
    if args.session:
        paths = [args.input_dir/f'{args.session}_{s}.rttm' for s in sources]
    else:
        paths = sorted(p for p in args.input_dir.glob('*.rttm')
                       if any(p.name.endswith(f'_{s}.rttm') for s in sources))
    if not paths:
        parser.error(f'No RTTM inputs found under {args.input_dir}')
    rows = []
    failed = 0
    for path in paths:
        try:
            if not path.is_file():
                raise FileNotFoundError(path)
            row = process(path, args.output_dir)
            rows.append(row)
            print(f"{row['session']} [{row['source']}]: {row['rttm_intervals']} RTTM -> "
                  f"{row['vad_intervals']} VAD | {float(row['speech_union_sec']):.3f}s speech | PASS")
        except (OSError, ValueError, OverflowError) as exc:
            failed += 1
            stem = path.stem.rsplit('_',1)
            row = {'session': stem[0], 'source': stem[-1], 'rttm_intervals': '',
                   'vad_intervals': '', 'speech_union_sec': '', 'validation': 'FAIL',
                   'error': str(exc), 'input': str(path), 'output': ''}
            rows.append(row)
            print(f'FAIL {path}: {exc}')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = args.output_dir/'vad_validation_report.csv'
    fields = ['session','source','rttm_intervals','vad_intervals','speech_union_sec','validation','error','input','output']
    with report.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f'Completed: {len(rows)-failed}/{len(rows)} passed. CSV report: {report}')
    print('NOTE: Development-only proxy from annotation-derived RTTMs; verify organizer oracle VAD policy.')
    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()