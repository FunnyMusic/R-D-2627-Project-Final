"""Summarize arithmetic mean recording DER; compare only matching coverage."""
import argparse
import csv
import math
from pathlib import Path
from statistics import mean


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path)
    args = parser.parse_args()
    runs = {}
    for path in sorted(args.runs.glob('*/der_results.csv')):
        values = {}
        with path.open(encoding='utf-8-sig', newline='') as f:
            for row in csv.DictReader(f):
                name, der = row['recording'], float(row['DER'])
                if name in values or not math.isfinite(der) or der < 0:
                    raise ValueError(f'Invalid or duplicate DER: {path}: {name}')
                values[name] = der
        if values:
            runs[path.parent.name] = values
    if not runs:
        parser.error('No nonempty DER result files found')
    common = set.intersection(*(set(v) for v in runs.values()))
    print('Run | N | mean DER (%) | common N | common mean DER (%)')
    for name, vals in runs.items():
        shared = f'{mean(vals[k] for k in sorted(common)):.4f}' if common else 'N/A'
        print(f'{name} | {len(vals)} | {mean(vals.values()):.4f} | {len(common)} | {shared}')
    print('Arithmetic recording means, not pooled DER. Compare common means only for identical scoring inputs.')


if __name__ == '__main__':
    main()
