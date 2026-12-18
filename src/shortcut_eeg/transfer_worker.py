"""Training worker for the cross-dataset test: trains on all eyes-closed subjects of one dataset, tests on another.

Started by scripts/04_cross_dataset.py, one process per GPU:
    python -m shortcut_eeg.transfer_worker <config.json> <worker id> <number of workers>
"""
import json
import os
import sys
import time
import traceback

import numpy as np
import torch
import torch.nn.functional as Fnn

from .common import predict
from .models import HP, supcon
from .svm import run_svm, svm_feat, svm_pairs

# ---------------- N3: cross-dataset on the 19 common 10-20 channels ----------------
def load19(ds, c='EC'):
    meta = np.load(f'{IN}/meta__{ds}.npz', allow_pickle=True); sids = meta['sids'].astype(str); y = meta['labels'].astype(int)
    mp = dict(zip(COMMON, CHJ['map'][ds])); X, S = [], []
    for i, s in enumerate(sids):
        z = np.load(f'{IN}/seg/{ds}/{c}/{s}.npz'); x = z['X'][~z['flat']]; up = [n.upper() for n in z['ch_names']]
        cols = []
        for n in COMMON:
            k = mp[n].upper()
            cols.append(x[:, up.index(k)] if k in up else np.zeros(x.shape[::2], np.float32))   # MODMA Cz = recording reference (zero)
        x = np.stack(cols, 1); x = x - x.mean(1, keepdims=True)                                  # CAR over the 19 channels
        X.append(x.astype(np.float32)); S.append(np.full(len(x), i))
    X = np.concatenate(X); subj = np.concatenate(S)
    sub = X[:, :, ::10].transpose(1, 0, 2).reshape(19, -1)                                        # dataset-level robust scaling (label-free)
    med = np.median(sub, 1)[None, :, None]; mad = 1.4826 * np.median(np.abs(sub - med[0]), 1)[None, :, None] + 1e-6
    return {'X': ((X - med) / mad).astype(np.float32), 'Xraw': X, 'subj': subj, 'y_subj': y, 'sids': sids, 'ch': COMMON, 'ds': ds}

def val_split(d, seed=2026):
    rng = np.random.default_rng(seed); va = []
    for lab in (0, 1):
        ids = np.where(d['y_subj'] == lab)[0]; va += list(rng.choice(ids, max(1, int(round(0.1 * len(ids)))), replace=False))
    va = np.isin(d['subj'], va); return np.where(~va)[0], np.where(va)[0]

def train_eval(model_name, S, T, seed=0):
    tr, va = val_split(S); yseg = S['y_subj'][S['subj']]
    if model_name == 'SVM':
        # SVM features use the unscaled 19-channel signal (relative power and asymmetry are scale-free)
        Sx = dict(S, X=S['Xraw']); Tx = {'X': T['Xraw']}
        Sx['F'] = svm_feat(S['Xraw'], svm_pairs('HUSM', COMMON, CHJ))
        from sklearn.svm import SVC; from sklearn.preprocessing import StandardScaler
        # inner selection as in N2, then fit on all source subjects
        Sx['ds'] = 'HUSM'; Sx['ch'] = COMMON
        _, extra = run_svm(Sx, tr, va, tr[:1], yseg, 'subject', seed, CHJ, CFG.get('n_jobs', 2))
        F = Sx['F']; fit = np.concatenate([tr, va]); scl = StandardScaler().fit(F[fit])
        clf = SVC(C=extra['svm_C'], gamma=extra['svm_gamma'], class_weight='balanced').fit(scl.transform(F[fit]), yseg[fit])
        Ft = svm_feat(T['Xraw'], svm_pairs('HUSM', COMMON, CHJ)); p = 1 / (1 + np.exp(-clf.decision_function(scl.transform(Ft))))
        return p, extra
    torch.manual_seed(seed); np.random.seed(seed)
    hp = dict(HP[model_name]); hp['batch'] = min(hp['batch'], CFG.get('batch_cap', 10**9))
    if 'resample' in hp:
        import scipy.signal
        up, down = hp['resample']; prep = lambda a: scipy.signal.resample_poly(a, up, down, axis=-1).astype(np.float32)
    else:
        prep = lambda a: a
    X = S['X']; model = hp['cls'](19, prep(X[:1]).shape[-1]).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=hp['lr'], betas=hp['betas'])
    cnt = np.bincount(yseg[tr], minlength=2); w = torch.tensor(len(tr) / (2 * np.maximum(cnt, 1)), dtype=torch.float32, device=DEV)
    scaler = torch.amp.GradScaler(enabled=DEV.type == 'cuda'); Xva, yva = prep(X[va]), yseg[va]
    best, best_ep, best_state, wait, hist = np.inf, -1, None, 0, []; rng = np.random.default_rng(seed)
    for ep in range(CFG['max_epochs']):
        model.train(); perm = rng.permutation(tr)
        for i in range(0, len(perm), hp['batch']):
            b = np.sort(perm[i:i + hp['batch']])
            if len(b) < 2: continue
            xb = torch.from_numpy(prep(X[b])).to(DEV); yb = torch.from_numpy(yseg[b]).to(DEV)
            with torch.autocast(DEV.type, enabled=DEV.type == 'cuda'):
                out = model(xb)
                loss = Fnn.cross_entropy(out[0], yb, weight=w) + hp.get('supcon', 0) * supcon(out[1], yb) if isinstance(out, tuple) else Fnn.cross_entropy(out, yb, weight=w)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        pv = np.clip(predict(model, Xva, DEV, fp32_fallback=False), 1e-6, 1 - 1e-6); ww = w.cpu().numpy()[yva]
        vl = float(-np.mean(ww * (yva * np.log(pv) + (1 - yva) * np.log(1 - pv))) / ww.mean()); hist.append(vl)
        if vl < best - 1e-4: best, best_ep, wait = vl, ep, 0; best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else: wait += 1
        if wait >= CFG['patience']: break
    model.load_state_dict(best_state)
    return predict(model, prep(T['X']), DEV, fp32_fallback=False), {'best_epoch': best_ep, 'n_epochs': len(hist)}

def main():
    global CFG, WID, NW, IN, OUT, DEV, CHJ, COMMON
    CFG = json.load(open(sys.argv[1])); WID, NW = int(sys.argv[2]), int(sys.argv[3])
    IN, OUT = CFG['in'], CFG['out']
    DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cudnn.benchmark = True
    if DEV.type == 'cpu': torch.set_num_threads(1)
    CHJ = json.load(open(f'{IN}/channels.json')); COMMON = CHJ['common']
    tasks = json.load(open(f"{OUT}/tasks.json"))[WID::NW]; cache = {}
    def get(ds):
        if ds not in cache:
            if len(cache) >= 2: cache.pop(next(iter(cache)))
            cache[ds] = load19(ds)
        return cache[ds]
    for t in tasks:
        fn = f"{OUT}/runs/{t['model']}_{t['src']}_to_{t['tgt']}.npz"; tag = fn[:-4]
        if os.path.exists(fn) or os.path.exists(tag + '.failed'): continue
        if os.path.exists(tag + '.running'):
            os.replace(tag + '.running', tag + '.failed'); print(f'[w{WID}] killed during {tag}, marked failed', flush=True); continue
        os.makedirs(os.path.dirname(fn), exist_ok=True); open(tag + '.running', 'w').write('1'); t0 = time.time()
        try:
            S, T = get(t['src']), get(t['tgt']); p, extra = train_eval(t['model'], S, T)
            ids = np.unique(T['subj']); ps = np.array([p[T['subj'] == i].mean() for i in ids]); yt = T['y_subj'][ids]
            np.savez(fn, n0_id=CFG['n0_id'], n3_id=CFG['n3_id'], model=t['model'], src=t['src'], tgt=t['tgt'], seg_p=p, seg_subject=T['sids'][T['subj']],
                     subj_ids=T['sids'][ids], subj_label=yt, subj_p=ps, seconds=time.time() - t0, **{k: v for k, v in extra.items()})
            os.remove(tag + '.running')
            print(f"[w{WID}] {t['model']} {t['src']} -> {t['tgt']}: subject acc {((ps >= .5) == yt).mean():.3f}, {time.time() - t0:.0f} s", flush=True)
        except Exception as e:
            os.replace(tag + '.running', tag + '.failed'); open(tag + '.failed', 'w').write(traceback.format_exc()); print(f'[w{WID}] failed {tag}: {e}', flush=True)
    print(f'[w{WID}] finished', flush=True)


if __name__ == '__main__':
    main()
