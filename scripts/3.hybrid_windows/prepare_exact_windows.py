"""Build timestamp-exact single-speaker windows from saved Pyannote region CSVs.

No model is loaded. No reference RTTM or speaker identities are used.
Overlaps are retained as metadata for a later, separate experiment.
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

START_KEYS = ('start', 'start_s', 'start_sec', 'start_time', 'start_seconds', 'onset')
END_KEYS = ('end', 'end_s', 'end_sec', 'end_time', 'end_seconds', 'offset')
STATE_KEYS = ('state', 'label', 'class', 'speech_state', 'predicted_state', 'prediction')


def field(row: dict, candidates: tuple[str, ...], explicit: str | None = None):
    normalized = {k.strip().lower(): k for k in row}
    if explicit:
        if explicit not in row:
            raise ValueError(f'Missing requested column {explicit!r}; found {list(row)}')
        return row[explicit]
    for item in candidates:
        if item in normalized:
            return row[normalized[item]]
    raise ValueError(f'No matching column for {candidates}; found {list(row)}')


def parse_state(value: str) -> int:
    s = str(value).strip().lower()
    aliases = {'0': 0, 'silence': 0, 'non_speech': 0, '1': 1,
               'single': 1, 'single_speaker': 1, 'single-speaker': 1,
               '2': 2, 'overlap': 2, 'overlapping': 2, 'overlapping_speech': 2}
    if s in aliases:
        return aliases[s]
    try:
        n = float(s)
        if n.is_integer() and int(n) in (0, 1, 2):
            return int(n)
    except ValueError:
        pass
    raise ValueError(f'Unknown speech state {value!r}')


def build_rows(path: Path, min_embed_seconds: float, start_col=None, end_col=None, state_col=None):
    with path.open(newline='', encoding='utf-8-sig') as fp:
        reader = csv.DictReader(fp)
        if not reader.fieldnames:
            raise ValueError(f'{path}: CSV header missing')
        results = []
        previous_end = -math.inf
        for lineno, row in enumerate(reader, 2):
            start = float(field(row, START_KEYS, start_col))
            end = float(field(row, END_KEYS, end_col))
            state = parse_state(field(row, STATE_KEYS, state_col))
            if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start:
                raise ValueError(f'{path}:{lineno}: invalid interval {start}..{end}')
            if start < previous_end - 1e-6:
                raise ValueError(f'{path}:{lineno}: overlapping or unsorted state regions')
            previous_end = end
            if state == 0:
                continue
            duration = end - start
            results.append(dict(
                recording=path.stem.removesuffix('_regions'),
                source_csv=str(path),
                start_sec=f'{start:.6f}', end_sec=f'{end:.6f}',
                duration_sec=f'{duration:.6f}', state=str(state),
                window_strategy='exact_region' if state == 1 else 'defer_overlap',
                embedding_eligible=str(state == 1 and duration >= min_embed_seconds).lower(),
                review_flag=('short_single' if state == 1 and duration < min_embed_seconds
                             else 'long_single_check_speaker_changes' if state == 1 and duration > 3.0
                             else 'overlap_needs_attribution' if state == 2 else ''),
            ))
        return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input', type=Path, help='A region CSV or directory containing region CSVs')
    p.add_argument('--output', type=Path, default=Path('outputs/3.hybrid_windows/exact_single_windows.csv'))
    p.add_argument('--min-embed-seconds', type=float, default=0.5,
                   help='Provisional eligibility threshold; short regions are RETAINED')
    p.add_argument('--start-column', default=None)
    p.add_argument('--end-column', default=None)
    p.add_argument('--state-column', default=None)
    p.add_argument('--include-all-csvs', action='store_true',
                   help='Only use for a directory containing region CSVs exclusively')
    args = p.parse_args()
    if args.min_embed_seconds < 0:
        p.error('--min-embed-seconds must be nonnegative')
    if args.input.is_file():
        files = [args.input]
    else:
        pattern = '*.csv' if args.include_all_csvs else '*regions*.csv'
        files = sorted(args.input.rglob(pattern))
    if not files:
        p.error('No region CSVs found. Pass a region CSV directly, or use --include-all-csvs if appropriate.')
    rows = []
    for path in files:
        rows.extend(build_rows(path, args.min_embed_seconds, args.start_column, args.end_column, args.state_column))
    columns = ('recording', 'source_csv', 'start_sec', 'end_sec', 'duration_sec',
               'state', 'window_strategy', 'embedding_eligible', 'review_flag')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='', encoding='utf-8') as fp:
        writer = csv.DictWriter(fp, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f'Input files: {len(files)}')
    print(f'Single regions: {sum(r["state"] == "1" for r in rows)}')
    print(f'Single regions eligible for embedding (provisional): {sum(r["embedding_eligible"] == "true" for r in rows)}')
    print(f'Overlap regions retained: {sum(r["state"] == "2" for r in rows)}')
    print(f'Window metadata: {args.output}')


if __name__ == '__main__':
    main()
