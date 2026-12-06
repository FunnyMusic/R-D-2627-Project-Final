"""EAR1 E6E: paired pretrained vs 10-step fine-tuned overlap evaluation.
Run from EAR1 project root; put alongside E2 and E4 scripts.
Inference uses audio only; RTTM is used for evaluation only.
"""
from __future__ import annotations
import argparse, csv, json, math, subprocess, sys, wave
from pathlib import Path
import numpy as np
import torch
from pyannote.audio import Model, Inference
from pyannote.audio.core.task import Specifications, Problem, Resolution
from ear1_overlap_threshold_sweep import read_vad, read_rttm, to_mask


def infer(model, audio, times, device=None):
    model.eval()
    def second_highest(x):
        return np.partition(x, -2, axis=-1)[..., -2, None]
    with torch.inference_mode():
        result = Inference(model, pre_aggregation_hook=second_highest, device=device)(str(audio))
    data = np.asarray(result.data, dtype=np.float64)
    if data.ndim != 2 or data.shape[1] != 1:
        raise RuntimeError(f'Unexpected score dimensions: {data.shape}')
    window = result.sliding_window
    centers = window.start + window.duration / 2 + np.arange(len(data)) * window.step
    finite = np.isfinite(data[:, 0])
    if not finite.any():
        raise RuntimeError('No finite scores')
    return np.clip(np.interp(times, centers[finite], data[finite, 0], left=0, right=0), 0, 1)


def calc(scores, vad, counts, threshold):
    overlap = (counts >= 2) & vad
    single = (counts == 1) & vad
    predicted = (scores >= threshold) & vad
    tp = int(np.count_nonzero(predicted & overlap))
    fp = int(np.count_nonzero(predicted & single))
    fn = int(np.count_nonzero((~predicted) & overlap))
    tn = int(np.count_nonzero((~predicted) & single))
    return dict(overlap_precision=tp / (tp+fp) if tp+fp else 0.,
                overlap_recall=tp / (tp+fn) if tp+fn else 0.,
                overlap_f1=2*tp / (2*tp+fp+fn) if 2*tp+fp+fn else 0.,
                single_frame_purity=tn/(tn+fn) if tn+fn else 0.,
                tp_frames=tp, fp_frames=fp, fn_frames=fn, tn_frames=tn)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--session', default='20260924-5')
    p.add_argument('--channel', choices=['D1', 'R1'], default='D1')
    p.add_argument('--checkpoint', default='outputs/checkpoints/E6D_D1_smoke/E6D_state_dict.pt')
    p.add_argument('--model', default='models/pyannote-segmentation-3.0/pytorch_model.bin')
    p.add_argument('--output-dir', default='outputs/2.pyannote/E6E_comparison')
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    args=p.parse_args()
    root=Path.cwd()
    if args.device == 'cuda' and not torch.cuda.is_available():
        p.error('CUDA was requested but no CUDA device is available')
    device=torch.device('cuda' if args.device == 'cuda' or (args.device == 'auto' and torch.cuda.is_available()) else 'cpu')
    print(f'Using inference device: {device}', flush=True)
    tag=f'{args.session}_{args.channel}'
    audio=root/'Train&Dev'/args.session/f'{args.channel}.WAV'
    if not audio.is_file():
        audio=root/'Train&Dev'/args.session/f'{args.channel}.wav'
    vad_file=root/'outputs/0.setup/vad'/f'{tag}.vad'
    rttm=root/'outputs/0.setup/rttm_correct'/f'{tag}.rttm'
    checkpoint=root/args.checkpoint
    for path in (audio,vad_file,rttm,checkpoint,root/args.model,root/'ear1_e4_speaker_analysis.py',root/'ear1_e3_clean_window_analysis.py'):
        if not path.is_file(): raise FileNotFoundError(path)
    # Guard against accidentally benchmarking on the training split.
    lines=(root/'split_tr56_dev7.lst').read_text(encoding='utf-8-sig').splitlines()
    part=''; train=set(); dev=set()
    for line in lines:
        line=line.strip()
        if line.startswith('Train Set'): part='train'
        elif line.startswith('Dev Set'): part='dev'
        elif line[:8].isdigit() and '-' in line:
            (train if part=='train' else dev if part=='dev' else set()).add(line)
    if args.session not in dev or args.session in train:
        raise RuntimeError(f'Refusing benchmark: {args.session} is not exclusively in development split')
    with wave.open(str(audio),'rb') as wf:
        duration=wf.getnframes()/wf.getframerate()
    step=.01
    n=math.ceil(duration/step)
    times=(np.arange(n, dtype=np.float64)+.5)*step
    vad=to_mask(read_vad(vad_file),n,step)
    counts=np.zeros(n,dtype=np.uint16)
    for intervals in read_rttm(rttm).values():
        counts+=to_mask(intervals,n,step).astype(np.uint16)
    discrepancy=int(np.count_nonzero(vad != (counts > 0)))
    if discrepancy:
        raise ValueError(f'VAD/RTTM mask disagreement: {discrepancy} frames. Regenerate and inspect first.')
    torch.serialization.add_safe_globals([torch.torch_version.TorchVersion,Specifications,Problem,Resolution])
    original=Model.from_pretrained(str(root/args.model))
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
    if not isinstance(saved,dict) or 'state_dict' not in saved:
        raise ValueError('Checkpoint requires a state_dict field')
    tuned=Model.from_pretrained(str(root/args.model))
    tuned.load_state_dict(saved['state_dict'],strict=True)
    original.to(device)
    tuned.to(device)
    out=root/args.output_dir
    out.mkdir(parents=True,exist_ok=True)
    metrics=[]
    for name,model in [('pretrained',original),('e6d_10step',tuned)]:
        print(f'[{name}] Running independent inference on {tag}', flush=True)
        scores=infer(model,audio,times,device)
        prefix=out/f'{tag}_{name}'
        np.savez_compressed(str(prefix)+'_overlap_scores.npz',time_seconds=times.astype(np.float32),overlap_score=scores.astype(np.float32),vad=vad.astype(np.uint8),reference_active_speakers=counts)
        subprocess.run([sys.executable,str(root/'ear1_e4_speaker_analysis.py'), '--scores',str(prefix)+'_overlap_scores.npz', '--rttm',str(rttm), '--output-prefix',str(prefix), '--thresholds','0.01','0.05','0.1', '--window-lengths','1.0'],cwd=root,check=True)
        with (Path(str(prefix)+'_summary.csv')).open(newline='',encoding='utf-8') as f:
            window_rows=list(csv.DictReader(f))
        for t in (.01,.05,.1):
            row=next(r for r in window_rows if abs(float(r['threshold'])-t)<1e-8)
            metrics.append(dict(session=args.session,channel=args.channel,model=name,threshold=t,**calc(scores,vad,counts,t),candidate_windows=int(row['candidate_windows']),clean_windows=int(row['clean_windows']),clean_window_fraction=float(row['clean_fraction']),speakers_with_selected_clean_windows=int(row['speakers_with_selected_clean_windows'])))
    report=out/f'{tag}_comparison.csv'
    with report.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(metrics[0]));writer.writeheader();writer.writerows(metrics)
    print('\nPaired development comparison:')
    for r in metrics:
        print(f"{r['model']:11s} threshold={r['threshold']:.2f} F1={r['overlap_f1']:.4f} recall={r['overlap_recall']:.4f} clean={r['clean_window_fraction']:.4f} speaker_coverage={r['speakers_with_selected_clean_windows']}")
    print('Saved:',report)
    print('Note: This is a 10-step smoke checkpoint, not a trained performance claim.')

if __name__=='__main__': main()
