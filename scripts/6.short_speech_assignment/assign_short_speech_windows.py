"""Assign unembedded short class-1 windows using embedded neighbors in same Pyannote parent region.

Diagnostic only: predicted class-2 regions remain unassigned. Reference RTTM is never read.
"""
import argparse
import csv
from pathlib import Path
from collections import defaultdict
import numpy as np

TOL = 1e-5


def read_csv(path):
    with open(path, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def reconstruct(hybrid_csv, embedded_csv, labels_file):
    hybrid = read_csv(hybrid_csv)
    embedded = read_csv(embedded_csv)
    labels = np.load(labels_file, allow_pickle=False)
    if labels.ndim != 1 or labels.dtype.kind not in 'iu' or np.any(labels < 0):
        raise ValueError('Cluster labels must be a 1-D nonnegative integer array')
    if len(embedded) != len(labels):
        raise ValueError('Embedding row/cluster-label count mismatch')
    if not hybrid or not embedded:
        raise ValueError('Empty input')
    recordings = {r['recording'] for r in hybrid}
    if len(recordings) != 1 or {r['recording'] for r in embedded} != recordings:
        raise ValueError('One matching recording is required')
    used = set()
    embedded_by_span = {}
    for row in embedded:
        idx = int(row['embedding_index'])
        if idx in used or idx < 0 or idx >= len(labels):
            raise ValueError('Duplicate or invalid embedding index')
        used.add(idx)
        if int(row['state']) != 1:
            raise ValueError('Embeddings must belong to class 1')
        key = (round(float(row['start_sec']), 6), round(float(row['end_sec']), 6))
        if key in embedded_by_span:
            raise ValueError('Repeated embedded window span')
        embedded_by_span[key] = int(labels[idx])
    if used != set(range(len(labels))):
        raise ValueError('Embedding indices must cover 0..N-1')

    windows = []
    matched = set()
    parents = defaultdict(list)
    for row in hybrid:
        a, b = float(row['start_sec']), float(row['end_sec'])
        if not np.isfinite([a,b]).all() or a < 0 or b <= a:
            raise ValueError('Invalid window times')
        state = int(row['state'])
        if state not in (1,2):
            raise ValueError('Expected only states 1 and 2')
        item = {'start':a, 'end':b, 'state':state, 'parent':row['parent_region_id'],
                'label':None, 'origin':'overlap_unassigned' if state == 2 else 'short_unassigned'}
        if state == 1:
            key = (round(a,6), round(b,6))
            if key in embedded_by_span:
                matched.add(key)
                item.update(label=embedded_by_span[key], origin='embedded')
            elif row['embedding_eligible'].lower() == 'true':
                raise ValueError(f'Eligible window has no embedding: {key}')
            parents[item['parent']].append(item)
        windows.append(item)
    if matched != set(embedded_by_span):
        raise ValueError('Embedded windows do not match hybrid windows')
    for parent, group in parents.items():
        group.sort(key=lambda x:x['start'])
        for previous, following in zip(group, group[1:]):
            if previous['end'] > following['start'] + TOL:
                raise ValueError(f'Overlapping windows in parent {parent}')
        anchors = [w for w in group if w['origin']=='embedded']
        for w in group:
            if w['origin'] != 'short_unassigned':
                continue
            # Only assign from a directly adjacent embedded window in the SAME original region.
            near = [a for a in anchors if abs(a['end']-w['start']) <= TOL or abs(a['start']-w['end']) <= TOL]
            if near:
                # Tie: choose the longer anchor, then earlier one, deterministically.
                nearest = sorted(near, key=lambda a: (-(a['end']-a['start']),a['start']))[0]
                w.update(label=nearest['label'],origin='same_parent_neighbor')
    # Class-1 windows from separate regions may touch but must never be merged across different speakers.
    assigned = [w for w in windows if w['label'] is not None]
    assigned.sort(key=lambda w:(w['start'],w['end']))
    for x,y in zip(assigned,assigned[1:]):
        if x['end'] > y['start'] + TOL:
            raise ValueError('Overlapping assigned windows')
    merged=[]
    for w in assigned:
        if merged and merged[-1][2] == w['label'] and abs(merged[-1][1]-w['start']) <= TOL:
            merged[-1]=(merged[-1][0],w['end'],w['label'])
        else:
            merged.append((w['start'],w['end'],w['label']))
    return next(iter(recordings)), windows, merged


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--hybrid-windows',type=Path,required=True)
    p.add_argument('--embedding-dir',type=Path,required=True)
    p.add_argument('--labels',default='cluster_labels_k4.npy')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--diagnostics',type=Path,default=None)
    a=p.parse_args()
    recording, windows, segments = reconstruct(a.hybrid_windows,a.embedding_dir/'windows.csv',a.embedding_dir/a.labels)
    session=recording.rsplit('_',1)[0]
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('w',encoding='utf-8',newline='\n') as f:
        for start,end,label in segments:
            f.write(f'SPEAKER {session} 1 {start:.6f} {end-start:.6f} <NA> <NA> SPK{label+1:02d} <NA> <NA>\n')
    diagnostics=a.diagnostics or a.output.with_suffix('.assignment.csv')
    diagnostics.parent.mkdir(parents=True,exist_ok=True)
    with diagnostics.open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f)
        writer.writerow(['start_sec','end_sec','duration_sec','state','parent_region_id','speaker_cluster','assignment_source'])
        for w in sorted(windows,key=lambda x:(x['start'],x['end'])):
            writer.writerow([f"{w['start']:.6f}",f"{w['end']:.6f}",f"{w['end']-w['start']:.6f}",w['state'],w['parent'],'' if w['label'] is None else f"SPK{w['label']+1:02d}",w['origin']])
    for origin in ['embedded','same_parent_neighbor','short_unassigned','overlap_unassigned']:
        group=[w for w in windows if w['origin']==origin]
        print(f'{origin}: {len(group)} windows, {sum(w["end"]-w["start"] for w in group):.2f} s')
    print(f'RTTM: {a.output} ({len(segments)} segments)')
    print(f'Diagnostics: {diagnostics}')
    print('Diagnostic only: no overlap speakers assigned; no reference RTTM used.')

if __name__=='__main__':
    main()
