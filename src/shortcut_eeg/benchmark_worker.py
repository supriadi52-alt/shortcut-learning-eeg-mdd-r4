"""Training worker for the benchmark: runs a list of (dataset, condition, split, fold, seed) runs of one model.

Started by scripts/03_benchmark.py, one process per GPU:
    python -m shortcut_eeg.benchmark_worker <config.json> <worker id> <number of workers>
Every run is saved as one .npz file, so an interrupted job continues where it stopped.
"""
import json
import os
import sys
import time
import traceback

import numpy as np
import torch
import torch.nn.functional as Fnn

from .common import BANDS, occlude, predict
from .models import HP, supcon
from .svm import run_svm

# ---------------- data ----------------
CACHE = {}
def load(ds, c):
    if (ds, c) in CACHE: return CACHE[ds, c]
    CACHE.clear()
    meta = np.load(f'{IN}/meta__{ds}.npz', allow_pickle=True); sids = meta['sids'].astype(str); y = meta['labels'].astype(int)
    X, S, idx = [], [], []
    for i, s in enumerate(sids):
        z = np.load(f'{IN}/seg/{ds}/{c}/{s}.npz'); x = z['X'][~z['flat']]
        X.append(x); S.append(np.full(len(x), i))
    d = {'X': np.concatenate(X), 'subj': np.concatenate(S), 'y_subj': y, 'sids': sids, 'meta': meta, 'ch': [str(n) for n in z['ch_names']]}
    CACHE[ds, c] = d; return d

def split_idx(d, split, fold):
    m, subj = d['meta'], d['subj']
    if split in ('subject', 'perm'):
        k = 'k10' if split == 'subject' else 'k5'
        tr, va, te = (np.isin(subj, m[f'{k}_f{fold}_{p}']) for p in ('train', 'val', 'test'))
        return np.where(tr)[0], np.where(va)[0], np.where(te)[0]
    # segment split: stratified random 10-fold over segments (subject-dependent protocol), validation 10% of training segments
    from sklearn.model_selection import StratifiedKFold
    yseg = d['y_subj'][subj]
    tr, te = list(StratifiedKFold(10, shuffle=True, random_state=2026).split(np.zeros(len(yseg)), yseg))[fold]
    rng = np.random.default_rng(2026 + 100 * fold); rng.shuffle(tr); nv = int(round(0.1 * len(tr)))
    return np.sort(tr[nv:]), np.sort(tr[:nv]), te

# ---------------- one run ----------------
def run(task):
    ds, c, split, fold, seed = task['ds'], task['c'], task['split'], task['fold'], task['seed']
    fn = f"{OUT}/runs/{MODEL}/{split}/{ds}_{c}_f{fold}_s{seed}.npz"
    if os.path.exists(fn): return 'skip'
    t0 = time.time(); d = load(ds, c); d['ds'] = ds; tr, va, te = split_idx(d, split, fold)
    ysub = d['y_subj'].copy()
    if split == 'perm':   # labels of the training (and validation) subjects permuted once; test subjects keep their true labels
        rng = np.random.default_rng(1000 + fold); fit = np.unique(d['subj'][np.concatenate([tr, va])]); ysub[fit] = rng.permutation(ysub[fit])
    yseg = ysub[d['subj']]; X = d['X']
    if MODEL == 'SVM':
        probs, extra = run_svm(d, tr, va, te, yseg, split, seed, CHJ, CFG.get('n_jobs', 2)); hist, tl, best_ep, n_par = [], [], -1, 0
    else:
        probs, extra, hist, tl, best_ep, n_par = train_dl(d, X, tr, va, te, yseg, seed)
    return save_run(fn, d, te, probs, extra, hist, tl, best_ep, n_par, len(tr), len(va), t0, ds, c, split, fold, seed)

def train_dl(d, X, tr, va, te, yseg, seed):
    sub = X[tr][:, :, ::10].transpose(1, 0, 2).reshape(X.shape[1], -1)       # training-fold robust per-channel standardisation
    med = np.median(sub, 1)[None, :, None].astype(np.float32); mad = (1.4826 * np.median(np.abs(sub - med[0]), 1))[None, :, None].astype(np.float32) + 1e-6
    norm = lambda a: (a - med) / mad
    torch.manual_seed(seed); np.random.seed(seed)
    hp = dict(HP[MODEL]); hp['batch'] = min(hp['batch'], CFG.get('batch_cap', 10**9))
    if 'resample' in hp:   # GCTNet: its kernels are defined at 100 Hz -> resample the 250-Hz segments to 100 Hz (4 s = 400 samples)
        import scipy.signal
        up, down = hp['resample']; prep = lambda a: scipy.signal.resample_poly(a, up, down, axis=-1).astype(np.float32)
    else:
        prep = lambda a: a
    T_in = prep(X[:1]).shape[-1]; model = hp['cls'](X.shape[1], T_in).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=hp['lr'], betas=hp['betas'])
    cnt = np.bincount(yseg[tr], minlength=2); w = torch.tensor(len(tr) / (2 * np.maximum(cnt, 1)), dtype=torch.float32, device=DEV)
    scaler = torch.amp.GradScaler(enabled=DEV.type == 'cuda')
    Xva, yva = prep(norm(X[va])), yseg[va]
    best, best_ep, best_state, wait, hist, tl = np.inf, -1, None, 0, [], []
    n_fp32, n_skip = 0, 0
    rng = np.random.default_rng(seed)
    for ep in range(CFG['max_epochs']):
        model.train(); perm = rng.permutation(tr); ls = []
        for i in range(0, len(perm), hp['batch']):
            b = np.sort(perm[i:i + hp['batch']])
            if len(b) < 2: continue
            xb = torch.from_numpy(prep(norm(X[b]))).to(DEV); yb = torch.from_numpy(yseg[b]).to(DEV)
            buf = {k: v.detach().clone() for k, v in model.named_buffers()}   # BatchNorm running stats: a non-finite forward would poison them
            def fwd(amp):
                with torch.autocast(DEV.type, enabled=amp and DEV.type == 'cuda'):
                    out = model(xb)
                    if isinstance(out, tuple): return Fnn.cross_entropy(out[0], yb, weight=w) + hp.get('supcon', 0) * supcon(out[1], yb)
                    return Fnn.cross_entropy(out, yb, weight=w)
            def restore():
                with torch.no_grad():
                    for k, v in model.named_buffers(): v.copy_(buf[k])
            loss = fwd(True)
            if not torch.isfinite(loss):   # fp16 overflow -> same batch in float32 (identical path for every finite batch)
                restore(); loss = fwd(False); n_fp32 += 1
                if not torch.isfinite(loss): restore(); n_skip += 1; continue
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); ls.append(float(loss))
            if not all(torch.isfinite(p).all() for p in model.parameters()): raise RuntimeError('non-finite weights after a step')
        pv = np.clip(predict(model, Xva, DEV), 1e-6, 1 - 1e-6)
        vl = float(-np.mean(w.cpu().numpy()[yva] * (yva * np.log(pv) + (1 - yva) * np.log(1 - pv))) / w.cpu().numpy()[yva].mean())
        vl = vl if np.isfinite(vl) else np.inf
        hist.append(vl); tl.append(float(np.mean(ls)) if ls else np.nan)
        if vl < best - 1e-4: best, best_ep, wait = vl, ep, 0; best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else: wait += 1
        if wait >= CFG['patience']: break
    assert best_state is not None, 'validation loss never finite'
    model.load_state_dict(best_state)
    Xte = norm(X[te]); probs = {b: predict(model, prep(occlude(Xte, rng_b)), DEV) for b, rng_b in BANDS.items()}
    if n_fp32 or n_skip: print(f'[w{WID}] float32 retries {n_fp32}, skipped batches {n_skip}', flush=True)
    return probs, {'n_fp32_retry': n_fp32, 'n_skipped': n_skip}, hist, tl, best_ep, sum(p.numel() for p in model.parameters())

def save_run(fn, d, te, probs, extra, hist, tl, best_ep, n_par, n_tr, n_va, t0, ds, c, split, fold, seed):
    subj_te = d['subj'][te]; ids = np.unique(subj_te)
    p_sub = np.array([probs['none'][subj_te == i].mean() for i in ids]); y_true = d['y_subj'][ids]
    os.makedirs(os.path.dirname(fn), exist_ok=True); tmp = fn + '.tmp.npz'
    np.savez(tmp, protocol_id=CFG['n0_id'], n2_id=CFG['n2_id'], model=MODEL, ds=ds, cond=c, split=split, fold=fold, seed=seed,
             seg_subject=d['sids'][subj_te], seg_label=d['y_subj'][subj_te], **{f'p_{b}': v for b, v in probs.items()},
             subj_ids=d['sids'][ids], subj_label=y_true, subj_p=p_sub, best_epoch=best_ep, n_epochs=len(hist), val_loss=np.array(hist),
             train_loss=np.array(tl), n_train_seg=n_tr, n_val_seg=n_va, n_params=n_par, seconds=time.time() - t0, **extra)
    os.replace(tmp, fn)
    acc = float(((p_sub >= .5) == y_true).mean())
    print(f'[w{WID}] {MODEL} {split} {ds} {c} f{fold} s{seed}: subject acc {acc:.3f}, best epoch {best_ep}/{len(hist)}, {time.time() - t0:.0f} s', flush=True)
    return 'done'

def main():
    global CFG, WID, NW, IN, OUT, MODEL, DEV, CHJ
    CFG = json.load(open(sys.argv[1])); WID, NW = int(sys.argv[2]), int(sys.argv[3])
    IN, OUT, MODEL = CFG['in'], CFG['out'], CFG['model']
    DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cudnn.benchmark = True
    if DEV.type == 'cpu': torch.set_num_threads(1)
    CHJ = json.load(open(f'{IN}/channels.json'))
    tasks = json.load(open(f"{OUT}/tasks_{MODEL}.json"))[WID::NW]
    for t in tasks:
        tag = f"{OUT}/runs/{MODEL}/{t['split']}/{t['ds']}_{t['c']}_f{t['fold']}_s{t['seed']}"
        if os.path.exists(tag + '.failed') or os.path.exists(tag + '.npz'): continue
        if os.path.exists(tag + '.running'):   # this worker died during the run (killed, e.g. out of memory): mark failed and do not retry it in this job
            os.replace(tag + '.running', tag + '.failed'); print(f'[w{WID}] killed during {tag}, marked failed', flush=True); continue
        os.makedirs(os.path.dirname(tag), exist_ok=True); open(tag + '.running', 'w').write(str(time.time()))
        try:
            run(t)
            if os.path.exists(tag + '.running'): os.remove(tag + '.running')
        except torch.cuda.OutOfMemoryError:
            os.remove(tag + '.running'); open(tag + '.failed', 'w').write(traceback.format_exc()); torch.cuda.empty_cache(); print(f'[w{WID}] OOM {tag}', flush=True)
        except RuntimeError as e:
            if 'CUDA' in str(e): os.remove(tag + '.running'); print(f'[w{WID}] CUDA error, exit 3: {e}', flush=True); sys.exit(3)
            os.replace(tag + '.running', tag + '.failed'); open(tag + '.failed', 'w').write(traceback.format_exc()); print(f'[w{WID}] failed {tag}: {e}', flush=True)
        except Exception as e:
            os.replace(tag + '.running', tag + '.failed'); open(tag + '.failed', 'w').write(traceback.format_exc()); print(f'[w{WID}] failed {tag}: {e}', flush=True)
    print(f'[w{WID}] finished', flush=True)


if __name__ == '__main__':
    main()
