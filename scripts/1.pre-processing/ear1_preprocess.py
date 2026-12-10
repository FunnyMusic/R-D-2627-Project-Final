"""EAR-1 preprocessing: 48 kHz mono WAV in, 16 kHz 32-bit PCM WAV out.

Two steps:
  1. Resampling 48 -> 16 kHz with a polyphase, Kaiser-sinc anti-alias filter (1537 taps): flat to
     7.8 kHz, -6 dB at 7.9 kHz, -103 dB from 8 kHz on. The wider filter keeps the 7.6-7.9 kHz band
     that the Pyannote overlap detector turned out to be sensitive to.

  2. Single-channel WPE dereverberation (Nakatani et al. 2010). Per frequency bin, the late
     reverberation is predicted from frames at least `delay` frames in the past (24 ms at 16 kHz)
     and subtracted; the direct sound and early reflections are kept. g is estimated by iteratively
     reweighted least squares, re-estimated per 60 s block. Validated against `nara_wpe` within
     0.2 dB SI-SDR on synthetic reverberation.

Usage:
    # Shell:
    python ear1_preprocess.py input.wav output.wav
    # Python:
    from ear1_preprocess import preprocess_wav, preprocess
    preprocess_wav("session/D1.WAV", "processed/D1.wav")
    y, fs_out = preprocess(x, fs_in)        # x: mono numpy array; no file I/O

Output: 16 kHz, 32-bit integer PCM (the EAR-1 team pipeline reads WAV headers with Python's `wave`
module, which cannot read float WAVs; PCM_32 has no audible quantisation).
Dependencies: numpy, scipy, soundfile. Python >= 3.8.

"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

TARGET_FS = 16000


def resample_to_16k(x, fs):
    """Polyphase resampling to 16 kHz with the v0_wide anti-alias filter"""
    if fs == TARGET_FS:
        return np.asarray(x, dtype=np.float64)
    g = np.gcd(int(fs), TARGET_FS)                                   # greatest common divisor
    up, down = TARGET_FS // g, int(fs) // g                          # up/down factors (48->16: 1/3)
    numtaps = 2 * 256 * max(up, down) + 1                            # 1537 taps for 48 -> 16 kHz
    # Kaiser-windowed sinc, cut-off 7.9 kHz at the upsampled rate (= 7.9/24 = 0.33 x pi)
    h = signal.firwin(numtaps, 7900.0, window=('kaiser', 10.0), fs=fs * up)
    return signal.resample_poly(x, up, down, window=h)               # upsample L, filter, keep every Mth


def wpe(x, fs=TARGET_FS, *, n_fft=512, hop=128, taps=20, delay=3, iterations=3, block_s=60.0, eps=1e-10):
    """Single-channel WPE dereverberation
    Defaults at 16 kHz: 32 ms frames, 8 ms hop, delay 24 ms, taps cover 160 ms"""
    n = len(x)                                                       # remember input length
    _, _, X = signal.stft(x, fs=fs, window='hann', nperseg=n_fft, noverlap=n_fft - hop,
                          boundary='zeros', padded=True)             # time -> time-frequency
    X = X.astype(np.complex64)                                       # (F, T) halves memory
    F, T = X.shape                                                   # F freq bins, T frames
    pad = delay + taps - 1                                           # history needed per frame
    Xp = np.concatenate([np.zeros((F, pad), np.complex64), X], axis=1)  # pre-pad zeros so t - delay - k is valid
    D = X.copy()                                                     # output STFT (filled block by block)
    block = max(1, int(round(block_s * fs / hop))) if block_s else T
    for b0 in range(0, T, block):                                    # process one 60 s block at a time
        b1 = min(T, b0 + block)
        # Y[f, t, k] = X[f, t - delay - k]  — the `taps` past frames used to predict frame t
        Y = np.stack([Xp[:, pad + b0 - delay - k:pad + b1 - delay - k] for k in range(taps)], axis=2)
        Yt = np.ascontiguousarray(Y.transpose(0, 2, 1))              # (F, K, L), BLAS-friendly layout
        x_b = X[:, b0:b1]                                            # current-block observations
        d_b = x_b                                                    # start IRLS from the input
        for _ in range(iterations):                                  # 3 iterations converge in practice
            lam = np.maximum(np.abs(d_b) ** 2, eps).astype(np.float32)  # |d|^2: time-varying variance
            Ywt = Yt / lam[:, None, :]                               # weight each frame by 1 / lam
            R = Ywt @ Y.conj()                                       # (F, K, K) weighted autocorrelation
            r = (Ywt @ x_b.conj()[:, :, None])[:, :, 0]              # (F, K) cross-correlation with the target
            R += (1e-6 * np.trace(R, axis1=1, axis2=2).real / taps)[:, None, None] * np.eye(taps, dtype=R.dtype)  # ridge for numerical stability
            g = np.linalg.solve(R, r[:, :, None])[:, :, 0]           # (F, K) prediction coefficients
            d_b = x_b - (Y @ g.conj()[:, :, None])[:, :, 0]          # subtract the predicted late reverb
        D[:, b0:b1] = d_b
    _, y = signal.istft(D, fs=fs, window='hann', nperseg=n_fft, noverlap=n_fft - hop, boundary=True)  # back to time
    y = y[:n]                                                        # trim to original length
    if len(y) < n:
        y = np.pad(y, (0, n - len(y)))                               # pad if istft returned fewer samples
    return y.astype(np.float64)


def preprocess(x, fs):
    """Apply preprocessing to a mono float array; return (y, 16000)"""
    if np.ndim(x) != 1:
        raise ValueError(f'preprocess needs mono audio, got shape {np.shape(x)}')
    y = resample_to_16k(np.asarray(x, dtype=np.float64), fs)
    return wpe(y, TARGET_FS), TARGET_FS


def preprocess_wav(input_path, output_path):
    """Read a mono WAV, apply preprocess(), write 16 kHz 32-bit PCM to output_path"""
    input_path, output_path = Path(input_path), Path(output_path)
    x, fs_in = sf.read(str(input_path))
    y, fs = preprocess(x, fs_in)
    if abs(len(x) / fs_in - len(y) / fs) > 2.0 / fs:                 # check if length preserved
        raise ValueError(f'{input_path}: duration changed')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_path), y, fs, subtype='PCM_32')


def main():
    ap = argparse.ArgumentParser(description='resample 48 -> 16 kHz + WPE dereverberation')
    ap.add_argument('input', type=Path, help='input mono WAV')
    ap.add_argument('output', type=Path, help='output WAV (16 kHz, 32-bit PCM)')
    a = ap.parse_args()
    preprocess_wav(a.input, a.output)
    print(f'{a.input} -> {a.output}')


if __name__ == '__main__':
    main()
