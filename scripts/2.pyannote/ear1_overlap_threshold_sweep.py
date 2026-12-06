"""EAR1 E2: save continuous pyannote overlap scores and evaluate VAD-masked thresholds.

Uses a locally downloaded pyannote/segmentation-3.0 checkpoint. Ground-truth
RTTM is used only for scoring, never to form overlap predictions.
"""
import argparse
import csv
import json
import math
import wave
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from pyannote.audio import Model, Inference
from pyannote.audio.core.task import Specifications, Problem, Resolution


def read_vad(path):
    intervals = []
    with open(path, encoding="utf-8") as f:
        for number, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            fields = line.split()
            if len(fields) != 2:
                raise ValueError(f"VAD line {number}: expected 'start end': {line}")
            start, end = map(float, fields)
            if end <= start:
                raise ValueError(f"VAD line {number}: invalid interval")
            intervals.append((start, end))
    return intervals


def read_rttm(path):
    speakers = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for number, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            fields = line.split()
            if fields[0] != "SPEAKER":
                continue
            if len(fields) < 8:
                raise ValueError(f"RTTM line {number}: malformed SPEAKER entry")
            start, duration = float(fields[3]), float(fields[4])
            if duration > 0:
                speakers[fields[7]].append((start, start + duration))
    if not speakers:
        raise ValueError("No valid SPEAKER intervals in RTTM")
    return speakers


def to_mask(intervals, size, frame_sec):
    # Each score belongs to the midpoint of its 10 ms evaluation frame.
    times = (np.arange(size, dtype=np.float64) + 0.5) * frame_sec
    mask = np.zeros(size, dtype=bool)
    for start, end in intervals:
        first = max(0, int(math.ceil(start / frame_sec - 0.5 - 1e-9)))
        last = min(size, int(math.ceil(end / frame_sec - 0.5 - 1e-9)))
        if last > first:
            mask[first:last] = True
    return mask


def safe_ratio(num, den):
    return float(num / den) if den else 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", required=True)
    parser.add_argument("--vad", required=True)
    parser.add_argument("--rttm", required=True)
    parser.add_argument("--model", default="models/pyannote-segmentation-3.0/pytorch_model.bin")
    parser.add_argument("--output-prefix", required=True)
    parser.add_argument("--frame-ms", type=int, default=10)
    args = parser.parse_args()

    if args.frame_ms <= 0:
        parser.error("--frame-ms must be positive")
    for p in (args.audio, args.vad, args.rttm, args.model):
        if not Path(p).is_file():
            raise FileNotFoundError(p)
    prefix = Path(args.output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(args.audio), "rb") as wav:
        duration = wav.getnframes() / wav.getframerate()
    frame_sec = args.frame_ms / 1000.0
    n = math.ceil(duration / frame_sec)

    torch.serialization.add_safe_globals([
        torch.torch_version.TorchVersion, Specifications, Problem, Resolution
    ])
    print("Loading trusted local model...")
    model = Model.from_pretrained(args.model)
    if model is None:
        raise RuntimeError("Could not load local checkpoint")
    model.eval()

    # The segmentation-3.0 powerset output is converted to multi-label
    # speaker activity probabilities by Inference. The second-highest
    # speaker score is evidence of >= 2 active speakers in a local chunk.
    # Aggregate the second-highest score across sliding chunks to obtain
    # a continuous overlap score that can be thresholded later.
    def second_highest(scores):
        if scores.shape[-1] < 2:
            raise ValueError("Expected at least two local speaker channels")
        return np.partition(scores, -2, axis=-1)[..., -2, None]

    inference = Inference(model, pre_aggregation_hook=second_highest)
    print("Extracting overlap scores from audio...")
    result = inference(str(args.audio))
    values = np.asarray(result.data, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 1:
        raise RuntimeError(f"Unexpected inference score shape: {values.shape}")
    sw = result.sliding_window
    score_times = sw.start + sw.duration / 2 + np.arange(len(values)) * sw.step
    native_scores = values[:, 0]
    valid = np.isfinite(native_scores)
    if not valid.any():
        raise RuntimeError("No finite overlap scores")
    times = (np.arange(n, dtype=np.float64) + 0.5) * frame_sec
    scores = np.interp(times, score_times[valid], native_scores[valid], left=0.0, right=0.0)
    scores = np.clip(scores, 0.0, 1.0)

    vad = to_mask(read_vad(args.vad), n, frame_sec)
    speaker_masks = [to_mask(iv, n, frame_sec) for iv in read_rttm(args.rttm).values()]
    active_count = np.zeros(n, dtype=np.uint16)
    for mask in speaker_masks:
        active_count += mask.astype(np.uint16)
    truth_overlap = active_count >= 2
    truth_single = active_count == 1
    vad_disagreement = int(np.count_nonzero(vad != (active_count > 0)))

    np.savez_compressed(str(prefix) + "_overlap_scores.npz",
                        time_seconds=times.astype(np.float32),
                        overlap_score=scores.astype(np.float32),
                        vad=vad.astype(np.uint8),
                        reference_active_speakers=active_count)
    print("Saved raw scores:", str(prefix) + "_overlap_scores.npz")

    summary = []
    for threshold in np.arange(0.1, 0.901, 0.05):
        predicted_overlap = vad & (scores >= threshold)
        pred_single = vad & ~predicted_overlap
        tp = int(np.count_nonzero(predicted_overlap & truth_overlap))
        fp = int(np.count_nonzero(predicted_overlap & ~truth_overlap))
        fn = int(np.count_nonzero(pred_single & truth_overlap))
        tn = int(np.count_nonzero(pred_single & truth_single))
        precision = safe_ratio(tp, tp + fp)
        recall = safe_ratio(tp, tp + fn)
        f1 = safe_ratio(2 * tp, 2 * tp + fp + fn)
        purity = safe_ratio(tn, tn + fn)
        coverage = safe_ratio(tn, int(np.count_nonzero(vad & truth_single)))
        summary.append(dict(threshold=round(float(threshold), 2),
                            overlap_precision=round(precision, 6),
                            overlap_recall=round(recall, 6),
                            overlap_f1=round(f1, 6),
                            single_purity=round(purity, 6),
                            single_coverage=round(coverage, 6),
                            tp_frames=tp, fp_frames=fp, fn_frames=fn, tn_frames=tn))
    out_csv = str(prefix) + "_threshold_sweep.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    metadata = dict(audio=args.audio, vad=args.vad, rttm=args.rttm,
                    model=args.model, duration_seconds=duration,
                    evaluation_frame_ms=args.frame_ms,
                    vad_rttm_disagreement_seconds=round(vad_disagreement * frame_sec, 4),
                    reference_overlap_seconds=round(int(np.count_nonzero(vad & truth_overlap)) * frame_sec, 4),
                    method="Second-highest local speaker probability, overlap-added across chunks; VAD-masked threshold; no hysteresis")
    with open(str(prefix) + "_threshold_meta.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    best = max(summary, key=lambda row: row["overlap_f1"])
    print("Saved sweep:", out_csv)
    print("VAD/RTTM disagreement (s):", metadata["vad_rttm_disagreement_seconds"])
    print("Best *on this session* by overlap F1 (not a held-out estimate):", best)
    print("NOTE: This raw-score threshold sweep does not reproduce the standard powerset pipeline's exact decision rule.")


if __name__ == "__main__":
    main()
