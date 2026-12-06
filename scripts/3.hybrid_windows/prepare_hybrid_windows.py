"""Experiment B: exact Pyannote class-1 regions capped at a maximum duration.

No oracle speaker identities or reference RTTMs are read. Class-2 regions are
retained as deferred metadata, not misrepresented as TitaNet-ready windows.
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

from prepare_exact_windows import build_rows

COLUMNS = ('recording', 'source_csv', 'parent_region_id', 'window_index',
           'start_sec', 'end_sec', 'duration_sec', 'state', 'window_strategy',
           'embedding_eligible', 'review_flag')


def make_hybrid_rows(region_rows: list[dict], max_seconds: float = 2.0,
                     min_embed_seconds: float = 0.5) -> list[dict]:
    if not math.isfinite(max_seconds) or max_seconds <= 0:
        raise ValueError('max_seconds must be positive and finite')
    if not math.isfinite(min_embed_seconds) or min_embed_seconds < 0:
        raise ValueError('min_embed_seconds must be nonnegative and finite')
    output = []
    for region_idx, row in enumerate(region_rows, 1):
        start, end, state = float(row['start_sec']), float(row['end_sec']), int(row['state'])
        if end <= start:
            raise ValueError(f'Invalid region {region_idx}: {start}..{end}')
        region_id = f"{row['recording']}_region{region_idx:05d}"
        if state == 2:
            output.append({
                **row, 'parent_region_id': region_id, 'window_index': '1',
                'window_strategy': 'defer_overlap', 'embedding_eligible': 'false',
                'review_flag': 'overlap_needs_attribution',
            })
            continue
        if state != 1:
            raise ValueError(f'Unexpected state {state} in non-silence rows')
        # Work with microseconds to match the saved E7C CSV precision and avoid
        # floating point accumulation (and accidental zero-length remainders).
        s_us, e_us = round(start * 1_000_000), round(end * 1_000_000)
        step_us = round(max_seconds * 1_000_000)
        if step_us < 1:
            raise ValueError('max_seconds must be at least 1 microsecond')
        window_idx = 0
        while s_us < e_us:
            window_idx += 1
            stop_us = min(s_us + step_us, e_us)
            duration = (stop_us - s_us) / 1_000_000
            eligible = duration >= min_embed_seconds
            output.append({
                'recording': row['recording'], 'source_csv': row['source_csv'],
                'parent_region_id': region_id, 'window_index': str(window_idx),
                'start_sec': f'{s_us / 1_000_000:.6f}',
                'end_sec': f'{stop_us / 1_000_000:.6f}',
                'duration_sec': f'{duration:.6f}', 'state': '1',
                'window_strategy': 'exact_capped',
                'embedding_eligible': str(eligible).lower(),
                'review_flag': 'short_single' if not eligible else '',
            })
            s_us = stop_us
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, help='E7C region CSV or directory containing *regions*.csv')
    parser.add_argument('--output', type=Path, default=Path('outputs/3.hybrid_windows/hybrid_windows.csv'))
    parser.add_argument('--max-seconds', type=float, default=2.0)
    parser.add_argument('--min-embed-seconds', type=float, default=0.5)
    args = parser.parse_args()
    if args.input.is_file():
        paths = [args.input]
    else:
        paths = sorted(args.input.rglob('*regions*.csv'))
    if not paths:
        parser.error('No region CSVs found')
    all_rows = []
    for path in paths:
        original = build_rows(path, args.min_embed_seconds)
        all_rows.extend(make_hybrid_rows(original, args.max_seconds, args.min_embed_seconds))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='', encoding='utf-8') as fp:
        writer = csv.DictWriter(fp, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(all_rows)
    singles = [r for r in all_rows if r['state'] == '1']
    print(f'Recordings: {len(paths)}')
    print(f'Class-1 windows: {len(singles)}')
    print(f'Class-1 embedding candidates: {sum(r["embedding_eligible"] == "true" for r in singles)}')
    print(f'Class-1 short windows preserved: {sum(r["embedding_eligible"] == "false" for r in singles)}')
    print(f'Class-2 regions deferred: {sum(r["state"] == "2" for r in all_rows)}')
    print(f'Output: {args.output}')


if __name__ == '__main__':
    main()
