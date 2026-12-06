"""Experiment D: attach nearby speaker identities to Pyannote state-2 regions.

Inference uses only Experiment C predicted RTTM and E7C state regions.
This is a proximity heuristic, NOT a learned overlap speaker recognizer.
"""
import argparse
import csv
from pathlib import Path


def read_rttm(path):
    rows = []
    for lineno, line in enumerate(Path(path).read_text(encoding='utf-8').splitlines(), 1):
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        x = line.split()
        if len(x) < 8 or x[0] != 'SPEAKER':
            raise ValueError(f'Invalid RTTM line {lineno}')
        a, dur = float(x[3]), float(x[4])
        if a < 0 or dur <= 0:
            raise ValueError(f'Invalid time on line {lineno}')
        rows.append((x[1], a, a + dur, x[7]))
    if not rows:
        raise ValueError('Predicted RTTM is empty')
    return rows


def read_overlap(path):
    with Path(path).open(newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        if not {'start_seconds', 'end_seconds', 'state'}.issubset(reader.fieldnames or []):
            raise ValueError('Expected E7C start_seconds,end_seconds,state columns')
        rows = [(float(r['start_seconds']), float(r['end_seconds'])) for r in reader if int(r['state']) == 2]
    if any(a < 0 or b <= a for a, b in rows):
        raise ValueError('Invalid overlap time')
    rows.sort()
    if any(b > c + 1e-5 for (_, b), (c, _) in zip(rows, rows[1:])):
        raise ValueError('Overlapping state-2 intervals')
    return rows


def choose_neighbors(predicted, overlaps, max_gap):
    if max_gap < 0:
        raise ValueError('max_gap must be nonnegative')
    # Predictors must not already cover state-2 intervals; otherwise they would double-count speaker activity.
    for a,b in overlaps:
        for _,s,e,_ in predicted:
            if min(e,b) - max(s,a) > 1e-5:
                raise ValueError(f'Existing RTTM overlaps state-2 region {a:.3f}-{b:.3f}')
    decisions=[]
    for a,b in overlaps:
        left = [(a-e, sp) for _,s,e,sp in predicted if e <= a+1e-5 and a-e <= max_gap+1e-5]
        right = [(s-b, sp) for _,s,e,sp in predicted if s >= b-1e-5 and s-b <= max_gap+1e-5]
        left.sort(key=lambda v:v[0]); right.sort(key=lambda v:v[0])
        ls = left[0][1] if left else None
        rs = right[0][1] if right else None
        identities = list(dict.fromkeys(v for v in (ls,rs) if v is not None))
        decisions.append({'start':a,'end':b,'left':ls or '', 'right':rs or '',
                          'speakers':identities, 'count':len(identities),
                          'status':'two_neighbors' if len(identities)==2 else ('one_neighbor' if identities else 'unassigned')})
    return decisions


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-rttm',type=Path,required=True)
    p.add_argument('--regions',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--max-gap',type=float,default=3.0,help='Maximum seconds from state-2 boundary to neighboring labeled speech')
    args=p.parse_args()
    predicted=read_rttm(args.base_rttm)
    sessions={x[0] for x in predicted}
    if len(sessions)!=1:
        raise ValueError('Expected one session in predicted RTTM')
    session=next(iter(sessions))
    overlaps=read_overlap(args.regions)
    decisions=choose_neighbors(predicted,overlaps,args.max_gap)
    extra=[(session,d['start'],d['end'],sp) for d in decisions for sp in d['speakers']]
    all_rows=sorted(predicted+extra,key=lambda x:(x[1],x[2],x[3]))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('w',encoding='utf-8',newline='\n') as f:
        for sess,a,b,sp in all_rows:
            f.write(f'SPEAKER {sess} 1 {a:.6f} {b-a:.6f} <NA> <NA> {sp} <NA> <NA>\n')
    diagnostic=args.output.with_suffix('.overlap_diagnostics.csv')
    with diagnostic.open('w',encoding='utf-8',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['start_sec','end_sec','left_speaker','right_speaker','speakers_assigned','assignment_count','status'])
        for d in decisions:
            writer.writerow([f"{d['start']:.6f}",f"{d['end']:.6f}",d['left'],d['right'],';'.join(d['speakers']),d['count'],d['status']])
    for status in ['two_neighbors','one_neighbor','unassigned']:
        found=[d for d in decisions if d['status']==status]
        print(f'{status}: {len(found)} regions, {sum(d["end"]-d["start"] for d in found):.2f} s')
    print(f'Existing RTTM segments preserved: {len(predicted)}')
    print(f'New RTTM speaker segments: {len(extra)}')
    print(f'RTTM: {args.output}')
    print(f'Diagnostics: {diagnostic}')
    print('Heuristic: two distinct neighbors -> two speakers; identical/one neighbor -> one; none -> unassigned.')

if __name__ == '__main__':
    main()
