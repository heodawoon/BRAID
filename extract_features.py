import argparse
import os
import time

import numpy as np
import pandas as pd
import torch

from braid.model import load_encoder

def load_windows(w, idx, window=50):
    bb, pp = [], []
    for i in idx:
        r = w.iloc[i]
        z = np.load(r.path)
        sl = slice(int(r.j) * window, int(r.j) * window + window)
        bb.append(z['bold'][:, sl]); pp.append(z['phase'][:, sl])
    return torch.from_numpy(np.stack(bb)).float(), torch.from_numpy(np.stack(pp)).float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--windows', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--root', default='.')
    ap.add_argument('--ckpt', default='checkpoint/braid_encoder.pt')
    ap.add_argument('--coords', default='data/coords_cc200.npy')
    ap.add_argument('--gpu', type=int, default=0)
    ap.add_argument('--cpu', action='store_true')
    ap.add_argument('--batch', type=int, default=8)
    a = ap.parse_args()
    a.ckpt, a.coords = os.path.join(a.root, a.ckpt), os.path.join(a.root, a.coords)
    dev = torch.device('cpu' if a.cpu or not torch.cuda.is_available() else f'cuda:{a.gpu}')
    if not a.out.endswith('.npz'):
        a.out += '.npz'
    if os.path.exists(a.out):
        raise SystemExit(f'exists, refusing to overwrite: {a.out}')

    enc = load_encoder(a.ckpt).to(dev).eval()
    for p in enc.parameters():
        p.requires_grad_(False)
    coords = torch.from_numpy(np.load(a.coords)).to(dev)
    w = pd.read_csv(a.windows)
    t0, Xl = time.time(), []
    for s in range(0, len(w), a.batch):
        bold, phase = load_windows(w, range(s, min(s + a.batch, len(w))))
        Xl.append(enc.features(bold.to(dev), phase.to(dev), coords).cpu().numpy())
    X = np.concatenate(Xl).astype(np.float32)
    assert np.isfinite(X).all()
    np.savez(a.out, X=X)
    print(f'{X.shape} -> {a.out} ({(time.time() - t0) / 60:.1f} min, {dev})', flush=True)


if __name__ == '__main__':
    main()
