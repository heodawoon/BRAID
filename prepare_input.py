import argparse
import os

import numpy as np
from scipy.signal import butter, filtfilt, hilbert, resample

TR = 2.0


def prepare(ts, tr, low=0.01, high=0.1, order=3):
    ts = np.asarray(ts, dtype=np.float32)
    if abs(tr - TR) > 1e-3:
        ts = resample(ts, int(round(ts.shape[-1] * tr / TR)), axis=-1).astype(np.float32)
    nyq = 0.5 / TR
    b, a = butter(order, [low / nyq, high / nyq], btype='band')
    xb = filtfilt(b, a, ts, axis=-1, padlen=min(3 * max(len(a), len(b)), ts.shape[-1] - 1))
    phase = np.angle(hilbert(xb, axis=-1)).astype(np.float32)
    bold = ((ts - ts.mean(-1, keepdims=True)) / (ts.std(-1, keepdims=True) + 1e-8)).astype(np.float32)
    return bold, phase


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ts', required=True)
    ap.add_argument('--tr', type=float, required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    if not a.out.endswith('.npz'):
        a.out += '.npz'
    if os.path.exists(a.out):
        raise SystemExit(f'exists, refusing to overwrite: {a.out}')
    ts = np.load(a.ts)
    if ts.ndim != 2 or ts.shape[0] != 200:
        raise SystemExit(f'expected (200, T) regional time series in CC200 order, got {ts.shape}')
    bold, phase = prepare(ts, a.tr)
    if bold.shape[-1] < 50:
        raise SystemExit(f'{bold.shape[-1]} samples at TR {TR} s: shorter than one 50-sample window')
    np.savez_compressed(a.out, bold=bold, phase=phase)
    print(f'{bold.shape} -> {a.out}', flush=True)


if __name__ == '__main__':
    main()
