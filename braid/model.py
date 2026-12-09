import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm


class BRAIDEncoder(nn.Module):
    def __init__(self, n_roi=200, d=32, d_key=8, n_heads=2, nerf_bands=4, spec_norm_c=0.9):
        super().__init__()
        R = n_roi
        self.n_roi, self.d, self.n_heads, self.nerf_bands = n_roi, d, n_heads, nerf_bands
        self.roi_w = nn.Parameter(torch.randn(R, d) * (1.0 / math.sqrt(d)))
        self.roi_b = nn.Parameter(torch.zeros(R, d))
        self.W_q = nn.Linear(2 * d, d_key, bias=False)
        self.W_v = nn.Linear(2 * d, d, bias=False)
        self.W_k = nn.Linear(2 * nerf_bands * 3, d_key, bias=False)
        bound = math.sqrt(3.0 / d)
        self.W_e = nn.Parameter(torch.empty(1, d).uniform_(-bound, bound).repeat(R, 1))
        self.W_merge = nn.Linear(2 * d, d, bias=False)
        self.W_h = nn.Linear(d, d, bias=False)
        self.hs_q = nn.Linear(2, 2, bias=False)
        self.hs_k = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            self.hs_q.weight.copy_(torch.eye(2))
            self.hs_k.weight.copy_(torch.eye(2))
        self.hs_scale = 1.0 / math.sqrt(2)
        loop = [self.W_v, self.W_merge, self.W_h]
        for w in loop:
            nn.init.orthogonal_(w.weight)
        for w in loop:
            spectral_norm(w, name='weight')
        self.spec_norm_c = float(spec_norm_c)
        self.register_buffer('_eye', torch.eye(R, dtype=torch.bool), persistent=False)

    def forward(self, x, phase, coords, time_mask=None, return_apr=False):
        B, R, T = x.shape
        H, d = self.n_heads, self.d
        keep_t = None
        if time_mask is not None:
            keep_t = (~time_mask).to(x.dtype)
            x = x * keep_t
        z = torch.zeros(B, R, d, device=x.device, dtype=x.dtype)
        apr = torch.zeros(B, R, R, device=x.device, dtype=x.dtype)
        c = self.spec_norm_c
        freqs = (2.0 ** torch.arange(self.nerf_bands, device=coords.device, dtype=coords.dtype)) * math.pi
        ang = coords[..., None] * freqs
        k_coord = self.W_k(torch.cat([ang.sin(), ang.cos()], dim=-1).flatten(-2))
        dq = k_coord.shape[-1] // H
        dv = d // H
        idx = torch.arange(R, device=x.device)
        zs, Gs = [], []
        for t in range(T):
            phi = phase[:, :, t]
            I_t = torch.cos(phi.unsqueeze(2) - phi.unsqueeze(1)).masked_fill(self._eye, 0.0)
            keep = keep_t[:, :, t] if keep_t is not None else None
            if keep is not None:
                I_t = I_t * keep.unsqueeze(-1) * keep.unsqueeze(1)
            e = x[:, :, t].unsqueeze(-1) * self.roi_w + self.roi_b
            f = torch.stack([torch.cos(phi), torch.sin(phi)], dim=-1)
            if keep is not None:
                f = f * keep.unsqueeze(-1)
            a = 1.0 / float(t + 1)
            apr = (1.0 - a) * apr + a * (torch.bmm(self.hs_q(f), self.hs_k(f).transpose(1, 2)) * self.hs_scale)
            if keep is None:
                M = apr
            else:
                M = (apr * keep.unsqueeze(-1) * keep.unsqueeze(1)).clone()
                dg = M[:, idx, idx]
                M[:, idx, idx] = torch.where(keep < 0.5, torch.full_like(dg, 1.0), dg)
            G = M / M.abs().sum(-1, keepdim=True).clamp_min(1e-8)
            zin = torch.cat([e, z], dim=-1)
            q, v = self.W_q(zin), F.linear(zin, self.W_v.weight * c)
            qh = q.view(B, R, H, dq).permute(0, 2, 1, 3)
            kh = k_coord.view(R, H, dq).permute(1, 0, 2)
            L = torch.einsum('bhrd,hsd->bhrs', qh, kh) * (1.0 / math.sqrt(dq))
            A = torch.softmax(L.masked_fill(self._eye[None, None], float('-inf')), dim=-1)
            vh = v.view(B, R, H, dv).permute(0, 2, 1, 3)
            mix = lambda W: torch.einsum('bhrs,bhsd->bhrd', W, vh).permute(0, 2, 1, 3).reshape(B, R, d)
            m = F.linear(torch.cat([mix(A), mix((I_t / R).unsqueeze(1).expand(-1, H, -1, -1))], dim=-1),
                         self.W_merge.weight * c)
            z = F.linear(torch.bmm(G, self.W_e * e + m), self.W_h.weight * c)
            zs.append(z)
            if return_apr:
                Gs.append(G)
        Z = torch.stack(zs, dim=1)
        return (Z, torch.stack(Gs, dim=1)) if return_apr else Z

    @torch.no_grad()
    def features(self, x, phase, coords):
        return self.forward(x, phase, coords).mean(1).reshape(x.shape[0], -1)


class Projector(nn.Module):
    def __init__(self, d_in, hidden, d_out):
        super().__init__()
        self.pre = nn.Identity()
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.BatchNorm1d(hidden), nn.GELU(), nn.Linear(hidden, d_out))

    def forward(self, x):
        B, N, d = x.shape
        return self.net(self.pre(x).reshape(B * N, d)).reshape(B, N, -1)


class BRAIDSSL(nn.Module):
    def __init__(self, n_roi=200, d=32, d_key=8, n_heads=2, nerf_bands=4, k=768, proj_hidden=256, proj_out=128,
                 predictor=True):
        super().__init__()
        self.encoder = BRAIDEncoder(n_roi, d, d_key, n_heads, nerf_bands)
        self.lin_k = nn.Linear(n_roi * d, k)
        self.k = k
        self.proj = Projector(k, proj_hidden, proj_out)
        self.pred = Projector(proj_out, proj_hidden, proj_out) if predictor else None
        self.proj_aux = Projector(d, proj_hidden, proj_out)
        self.pred_aux = Projector(proj_out, proj_hidden, proj_out) if predictor else None

    def features(self, bold, phase, coords, mask=None):
        zb = self.encoder(bold, phase, coords, mask).mean(1)
        return self.lin_k(zb.flatten(1)).unsqueeze(1)

    def forward(self, bold, phase, coords, mask=None, use_pred=True, with_aux=True):
        zb = self.encoder(bold, phase, coords, mask).mean(1)
        h = self.proj(self.lin_k(zb.flatten(1)).unsqueeze(1))
        out = self.pred(h) if (use_pred and self.pred is not None) else h
        if not with_aux:
            return out
        ha = self.proj_aux(zb)
        return out, (self.pred_aux(ha) if (use_pred and self.pred_aux is not None) else ha)


def load_encoder(path, map_location='cpu'):
    m = BRAIDEncoder()
    m.load_state_dict(torch.load(path, map_location=map_location, weights_only=True), strict=True)
    return m


def load_ssl(path, which='student', map_location='cpu'):
    sd = torch.load(path, map_location=map_location, weights_only=True)
    pre = which + '.'
    m = BRAIDSSL(predictor=(which == 'student'))
    m.load_state_dict({k[len(pre):]: v for k, v in sd.items() if k.startswith(pre)}, strict=True)
    return m


def save_ssl(path, student, teacher):
    sd = {}
    for w, m in (('student', student), ('teacher', teacher)):
        sd.update({f'{w}.{k}': v.detach().cpu().clone() for k, v in m.state_dict().items()})
    torch.save(sd, path)
