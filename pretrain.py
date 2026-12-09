import argparse
import json
import math
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from braid.model import BRAIDSSL, save_ssl
from braid.ssl import PretrainWindows, patch_mask, ssl_loss


def build(cfg, dev):
    kw = dict(d=cfg['d_hidden'], d_key=cfg['d_key'], n_heads=cfg['n_heads'], nerf_bands=cfg['nerf_bands'],
              k=cfg['feat_pool_dim'], proj_hidden=cfg['proj_hidden'], proj_out=cfg['proj_out'])
    student = BRAIDSSL(predictor=True, **kw).to(dev)
    teacher = BRAIDSSL(predictor=False, **kw).to(dev)
    teacher.load_state_dict({k: v for k, v in student.state_dict().items()
                             if not k.startswith(('pred.', 'pred_aux.'))}, strict=True)
    for p in teacher.parameters():
        p.requires_grad_(False)
    return student, teacher


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='.')
    ap.add_argument('--config', default='configs/pretrain_final.json')
    ap.add_argument('--cache', required=True)
    ap.add_argument('--coords', default='data/coords_cc200.npy')
    ap.add_argument('--out', required=True)
    ap.add_argument('--gpu', type=int, default=0)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--epochs', type=int, default=None)
    a = ap.parse_args()
    a.config, a.coords = os.path.join(a.root, a.config), os.path.join(a.root, a.coords)
    cfg = json.load(open(a.config))
    if a.epochs is not None:
        cfg['epochs'] = a.epochs
    os.makedirs(a.out, exist_ok=True)
    json.dump(cfg, open(os.path.join(a.out, 'config.json'), 'w'), indent=1)

    dev = 'cuda:%d' % a.gpu if torch.cuda.is_available() else 'cpu'

    tr_ds = PretrainWindows(a.cache, cfg['window'], cfg['max_per_scan'])
    ld_tr = DataLoader(tr_ds, batch_size=cfg['batch_size'], shuffle=True, num_workers=cfg['num_workers'],
                       drop_last=True)
    coords = torch.from_numpy(np.load(a.coords)).to(dev)
    R, T = int(coords.shape[0]), cfg['window']

    student, teacher = build(cfg, dev)
    opt = torch.optim.AdamW(student.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    print('train %d windows  d=%d  mask=patch frac=%.2f patch=%d'
          % (len(tr_ds), cfg['d_hidden'], cfg['mask_frac'], cfg['mask_patch']), flush=True)

    hist, ep0 = [], 0
    if a.resume and os.path.exists(os.path.join(a.out, 'resume.pt')):
        c = torch.load(os.path.join(a.out, 'resume.pt'), map_location=dev, weights_only=True)
        student.load_state_dict(c['student']); teacher.load_state_dict(c['teacher']); opt.load_state_dict(c['opt'])
        ep0 = int(c['ep']) + 1
        hp = os.path.join(a.out, 'history.json')
        if os.path.exists(hp):
            hist = [r for r in json.load(open(hp)) if r['ep'] < ep0]
        print('resume from ep%d' % ep0, flush=True)

    for ep in range(ep0, cfg['epochs']):
        lr_min = cfg['lr_min']
        lr_now = lr_min + (cfg['lr'] - lr_min) * (1 + math.cos(math.pi * ep / max(cfg['epochs'], 1))) / 2
        for gp in opt.param_groups:
            gp['lr'] = lr_now
        student.train(); teacher.train()
        sm = sr = n = 0
        for bold, phase, bold_t, phase_t, _ in ld_tr:
            bold, phase = bold.to(dev), phase.to(dev)
            bold_t, phase_t = bold_t.to(dev), phase_t.to(dev)
            B = bold.shape[0]
            mask = patch_mask(B, R, T, cfg['mask_frac'], cfg['mask_patch'], dev)
            outs_s = student(bold, phase, coords, mask=mask)
            with torch.no_grad():
                outs_t = teacher(bold_t, phase_t, coords, mask=None, use_pred=False)
            loss, lm, lr_ = ssl_loss(outs_s, outs_t, cfg['rate_eps'], cfg['lambda_rate'], cfg['aux_weight'])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                sp = dict(student.named_parameters())
                for name, pt in teacher.named_parameters():
                    pt.mul_(cfg['ema']).add_(sp[name].detach(), alpha=1 - cfg['ema'])
            sm += float(lm.detach()) * B; sr += float(lr_.detach()) * B; n += B
        row = dict(ep=ep, match=sm / max(n, 1), rate=sr / max(n, 1), lr=lr_now)
        hist.append(row)
        print('ep%d match=%.4f rate=%.4f  lr=%.2e' % (ep, row['match'], row['rate'], lr_now), flush=True)
        torch.save({'student': student.state_dict(), 'teacher': teacher.state_dict(), 'opt': opt.state_dict(),
                    'ep': ep}, os.path.join(a.out, 'resume.pt'))
        if (ep + 1) in cfg['save_epochs']:
            save_ssl(os.path.join(a.out, 'ep%d.pt' % (ep + 1)), student, teacher)
        json.dump(hist, open(os.path.join(a.out, 'history.json'), 'w'), indent=1)
    print('done', flush=True)


if __name__ == '__main__':
    main()
