import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


class PretrainWindows(Dataset):
    def __init__(self, cache, window=50, max_per_scan=4):
        m = pd.read_csv(os.path.join(cache, 'cache_manifest.csv'))
        self.cache, self.window = cache, window
        self.datasets = sorted(m['dataset'].unique())
        self.index = []
        for r in m.itertuples(index=False):
            T = int(r.T)
            n = max(0, T // window)
            if max_per_scan:
                n = min(n, max_per_scan)
            for j in range(n):
                if j * window + window > T:
                    break
                self.index.append((r.cache_key, j * window, self.datasets.index(r.dataset)))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        key, s, ds = self.index[i]
        z = np.load(os.path.join(self.cache, 'scans', key + '.npz'))
        w = self.window
        b = torch.from_numpy(z['bold'][:, s:s + w].copy())
        p = torch.from_numpy(z['phase'][:, s:s + w].copy())
        return b, p, b, p, ds


def patch_mask(B, R, T, frac, patch, device):
    npat = max(1, T // patch)
    kp = max(1, int(round(frac * npat)))
    m = torch.zeros(B, R, T, dtype=torch.bool, device=device)
    for b in range(B):
        for p in torch.randperm(npat, device=device)[:kp]:
            m[b, :, slice(int(p) * patch, min((int(p) + 1) * patch, T))] = True
    return m


def match_loss(p_s, q_t):
    per = 1 - (F.normalize(p_s, dim=-1) * F.normalize(q_t.detach(), dim=-1)).sum(-1)
    return per.mean()


def coding_rate_loss(Z, eps=0.5):
    n, d = Z.shape
    Z = F.normalize(Z, dim=-1)
    cov = (Z.T @ Z) * (d / (n * eps ** 2))
    L, info = torch.linalg.cholesky_ex(torch.eye(d, device=Z.device, dtype=Z.dtype) + cov)
    if int(info) != 0:
        raise FloatingPointError('coding_rate_loss: Cholesky failed')
    return -L.diagonal().clamp_min(1e-12).log().sum()


def ssl_loss(outs_s, outs_t, rate_eps=0.5, lambda_rate=1.0, aux_weight=1.0):
    (p_s, p_sa), (q_t, q_ta) = outs_s, outs_t
    lm = match_loss(p_s, q_t)
    lr_ = coding_rate_loss(p_s.reshape(-1, p_s.shape[-1]), rate_eps)
    lma = match_loss(p_sa, q_ta)
    lra = coding_rate_loss(p_sa.reshape(-1, p_sa.shape[-1]), rate_eps)
    loss = lm + lambda_rate * lr_ + aux_weight * (lma + lambda_rate * lra)
    return loss, lm, lr_
