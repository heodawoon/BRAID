import argparse

import numpy as np
import pandas as pd

from braid.probe import run_cell


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--feats', required=True)
    ap.add_argument('--windows', required=True)
    ap.add_argument('--folds', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    X = np.load(a.feats)['X']
    w = pd.read_csv(a.windows)
    assert len(w) == len(X), 'features do not follow the window CSV'
    subs, sid = np.unique(w.subject.astype(str).to_numpy(), return_inverse=True)
    code = {s: i for i, s in enumerate(subs)}
    y = w.label.to_numpy().astype(int)
    folds = pd.read_csv(a.folds)
    folds['sid'] = folds.subject.astype(str).map(code)
    assert folds.sid.notna().all(), 'folds.csv has subjects that are not in windows.csv'
    rows = []
    for (rep, fold), f in folds.groupby(['rep', 'fold'], sort=True):
        r = run_cell(X, y, sid, f[f.role == 'trainval'].sid.to_numpy(), f[f.role == 'test'].sid.to_numpy())
        rows.append(dict(rep=rep, fold=fold, **r))
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    print(f'AUC {df.auc.mean():.4f} ± {df.auc.std(ddof=0):.4f}  bACC {df.bacc.mean():.2f}  F1 {df.f1.mean():.2f}  '
          f'({len(df)} folds)', flush=True)


if __name__ == '__main__':
    main()
