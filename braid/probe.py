import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

CS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)


def _lr(C):
    return Pipeline([('sc', StandardScaler()),
                     ('lr', LogisticRegression(C=C, max_iter=3000, class_weight='balanced'))])


def subject_split(sid, frac=0.8):
    sid = np.asarray(sid)
    subs = np.unique(sid)
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(subs))
    k = max(1, int(round(frac * len(subs))))
    tr_s = set(subs[perm[:k]].tolist())
    m = np.array([x in tr_s for x in sid])
    if m.all() or (~m).all():
        idx = rng.permutation(len(sid)); cut = int(frac * len(sid))
        return idx[:cut], idx[cut:]
    return np.where(m)[0], np.where(~m)[0]


def subject_mean(v, y, sid):
    us = np.unique(sid)
    return (np.array([v[sid == u].mean(0) for u in us]), np.array([y[sid == u][0] for u in us]))


def probe_binary(Xtr, ytr, str_, Xte, yte, ste):
    tr, va = subject_split(str_)
    best = None
    for C in CS:
        m = _lr(C).fit(Xtr[tr], ytr[tr])
        s = roc_auc_score(ytr[va], m.predict_proba(Xtr[va])[:, 1])
        if best is None or s > best[0]:
            best = (s, C)
    m = _lr(best[1]).fit(Xtr, ytr)
    sc, y = subject_mean(m.decision_function(Xte), yte, ste)
    yh = (sc >= 0).astype(int)
    tp = int(((yh == 1) & (y == 1)).sum()); tn = int(((yh == 0) & (y == 0)).sum())
    fp = int(((yh == 1) & (y == 0)).sum()); fn = int(((yh == 0) & (y == 1)).sum())
    sen, spec = tp / (tp + fn), tn / (tn + fp)
    f1p = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    f1n = 2 * tn / (2 * tn + fn + fp) if (2 * tn + fn + fp) else 0.0
    return dict(auc=float(roc_auc_score(y, sc)), bacc=100 * float(np.nanmean([sen, spec])), f1=100 * (f1p + f1n) / 2,
                C=best[1], val_auc=float(best[0]), n_test=int(len(y)))


def probe_multiclass(Xtr, ytr, str_, Xte, yte, ste):
    tr, va = subject_split(str_)
    K = int(max(ytr.max(), yte.max())) + 1

    def macro(y, P):
        ok = [k for k in range(K) if 0 < (y == k).sum() < len(y)]
        return float(np.mean([roc_auc_score((y == k).astype(int), P[:, k]) for k in ok])) if ok else float('nan')

    best = None
    for C in CS:
        m = _lr(C).fit(Xtr[tr], ytr[tr])
        s = macro(ytr[va], m.predict_proba(Xtr[va]))
        if best is None or (np.isfinite(s) and s > best[0]):
            best = (s, C)
    m = _lr(best[1]).fit(Xtr, ytr)
    Z = m.decision_function(Xte)
    Zs, y = subject_mean(Z, yte, ste)
    P = np.exp(Zs - Zs.max(1, keepdims=True))
    P = P / P.sum(1, keepdims=True)
    yh = P.argmax(1)
    return dict(auc=macro(y, P), bacc=100 * float(balanced_accuracy_score(y, yh)),
                f1=100 * float(f1_score(y, yh, average='macro', zero_division=0)),
                C=best[1], val_auc=float(best[0]), n_test=int(len(y)))


def run_cell(X, y, sid, train_sids, test_sids):
    mtr, mte = np.isin(sid, train_sids), np.isin(sid, test_sids)
    args = (X[mtr], y[mtr], sid[mtr], X[mte], y[mte], sid[mte])
    if len(np.unique(y)) > 2:
        return probe_multiclass(*args)
    return probe_binary(*args)
