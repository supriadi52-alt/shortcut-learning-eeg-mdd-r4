"""Band-power support vector machine: features, inner model selection and test-time band occlusion."""
import numpy as np

from .common import BANDS, occlude

SVM_BANDS = [(0.5, 4), (4, 8), (8, 13), (13, 30), (30, 45)]
def svm_pairs(ds, names, chj):
    import re
    up = [n.upper() for n in names]; pairs = []
    if ds == 'MODMA':   # EGI net: homologous pairs through the 10-20 equivalents in channels.json
        m = dict(zip(chj['common'], chj['map']['MODMA']))
        for l, r in [('Fp1', 'Fp2'), ('F3', 'F4'), ('F7', 'F8'), ('C3', 'C4'), ('T7', 'T8'), ('P3', 'P4'), ('P7', 'P8'), ('O1', 'O2')]:
            if m[l].upper() in up and m[r].upper() in up: pairs.append((up.index(m[l].upper()), up.index(m[r].upper())))
        return pairs
    for i, n in enumerate(up):   # 10-20 / 10-10 names: odd number = left, next even number with the same prefix = right
        g = re.match(r'^([A-Z]+)(\d+)$', n)
        if g and int(g.group(2)) % 2 == 1 and f'{g.group(1)}{int(g.group(2)) + 1}' in up:
            pairs.append((i, up.index(f'{g.group(1)}{int(g.group(2)) + 1}')))
    return pairs

def svm_feat(X, pairs, chunk=500):
    import scipy.signal
    out = []
    for i in range(0, len(X), chunk):
        f, P = scipy.signal.welch(X[i:i + chunk].astype(np.float64), 250., nperseg=500, axis=-1)
        bp = np.stack([P[..., (f >= a) & (f < b)].sum(-1) for a, b in SVM_BANDS], -1)            # (n, C, 5)
        rel = bp / P[..., (f >= 0.5) & (f < 45)].sum(-1)[..., None]
        al = bp[..., 2]; L, R = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
        asym = (al[:, R] - al[:, L]) / (al[:, R] + al[:, L] + 1e-12)
        out.append(np.concatenate([rel.reshape(len(rel), -1), asym], 1).astype(np.float32))
    return np.concatenate(out)

def run_svm(d, tr, va, te, yseg, split, seed, chj, n_jobs=2):
    from sklearn.svm import SVC
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
    from sklearn.metrics import roc_auc_score
    from joblib import Parallel, delayed
    pairs = svm_pairs(d['ds'], d['ch'], chj)
    if 'F' not in d: d['F'] = svm_feat(d['X'], pairs)
    fit = np.concatenate([tr, va]); F, subj = d['F'], d['subj']
    rng = np.random.default_rng(2026)
    # inner selection set: at most 20 segments per training subject (subject splits) or 3000 segments (segment split), for speed
    if split == 'segment':
        sel = rng.choice(fit, min(len(fit), 3000), replace=False); cv = StratifiedKFold(3, shuffle=True, random_state=2026).split(sel, yseg[sel])
    else:
        sel = np.concatenate([rng.permutation(fit[subj[fit] == s])[:20] for s in np.unique(subj[fit])])
        cv = StratifiedGroupKFold(3, shuffle=True, random_state=2026).split(sel, yseg[sel], subj[sel])
    cv = list(cv); nf = F.shape[1]
    grid = [(C, g / nf) for C in (0.1, 1, 10, 100) for g in (0.1, 1, 10)]
    def score(C, g):
        sc = []
        for a, b in cv:
            ia, ib = sel[a], sel[b]; s_ = StandardScaler().fit(F[ia])
            dec = SVC(C=C, gamma=g, class_weight='balanced').fit(s_.transform(F[ia]), yseg[ia]).decision_function(s_.transform(F[ib]))
            if split == 'segment': sc.append(roc_auc_score(yseg[ib], dec))
            else:
                u = np.unique(subj[ib]); sc.append(roc_auc_score([yseg[ib][subj[ib] == k][0] for k in u], [dec[subj[ib] == k].mean() for k in u]))
        return float(np.mean(sc))
    scores = Parallel(n_jobs=n_jobs)(delayed(score)(C, g) for C, g in grid)
    C, g = grid[int(np.argmax(scores))]
    scl = StandardScaler().fit(F[fit]); clf = SVC(C=C, gamma=g, class_weight='balanced').fit(scl.transform(F[fit]), yseg[fit])
    Xte = d['X'][te]
    prob = lambda Ft: 1 / (1 + np.exp(-clf.decision_function(scl.transform(Ft))))   # monotone map of the decision value; 0.5 = SVM boundary
    probs = {b: (prob(F[te]) if band is None else prob(svm_feat(occlude(Xte, band), pairs))) for b, band in BANDS.items()}
    return probs, {'svm_C': C, 'svm_gamma': g, 'svm_inner_auc': max(scores), 'n_features': nf, 'n_pairs': len(pairs)}
