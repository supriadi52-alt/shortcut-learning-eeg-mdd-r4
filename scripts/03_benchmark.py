"""Step 3: train and test one model on every dataset and condition, under three evaluation protocols, with band occlusion.

Usage:
    python scripts/03_benchmark.py --config config.yaml --model EEGNet          # also EEGConformer, GCTNet, SVM
    python scripts/03_benchmark.py --config config.yaml --model EEGNet --long-segment

Protocols (folds from step 1, identical for every model):
    subject   stratified subject-wise 10-fold, training seeds 0, 1, 2
    segment   stratified random 10-fold over segments (segments of a test subject also appear in training), seed 0
    perm      subject-wise 5-fold with the training subjects' labels permuted once, seed 0 (chance reference)
Every test segment is also predicted with one band removed (0.5-4, 4-8, 8-13, 13-30, 30-45 Hz; FFT zeroing, no retraining).
With --long-segment, only the segment protocol runs, with at most 300 epochs and patience 100 (EEGNet and EEG Conformer).

Deep models: original optimiser settings; at most 100 epochs with early stopping on the validation loss (patience 20);
validation = 10 % of the training subjects of each class; class-weighted cross-entropy; mixed precision on a GPU.
One worker process per GPU (the SVM runs on two CPU workers). Resumable: every run is one file in
<output>/03_benchmark/runs (or 03b_segment_long/runs).
"""
import glob
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, 'src'))
from shortcut_eeg.config import DATASETS, load_config, parser, step_dir  # noqa: E402
from shortcut_eeg.launcher import n_workers, run_workers  # noqa: E402

p = parser(__doc__.splitlines()[0])
p.add_argument('--model', required=True, choices=['EEGNet', 'EEGConformer', 'GCTNet', 'SVM'])
p.add_argument('--long-segment', action='store_true', help='segment protocol only, 300 epochs, patience 100')
args = p.parse_args()
CFG = load_config(args.config); QUICK = CFG['quick']
MODEL = args.model

if args.long_segment:
    SPLITS = {'segment': [0]}; MAX_EPOCHS, PATIENCE = 300, 100; OUT = step_dir(CFG, 'segment_long')
else:
    SPLITS = {'subject': [0, 1, 2], 'segment': [0], 'perm': [0]}; MAX_EPOCHS, PATIENCE = 100, 20; OUT = step_dir(CFG, 'benchmark')
if MODEL == 'SVM': SPLITS = {k: [0] for k in SPLITS}   # the SVM is deterministic: one run per fold
if QUICK: MAX_EPOCHS, PATIENCE = 3, 2; SPLITS = {k: [0] for k in SPLITS}
IN = step_dir(CFG, 'data')

N0_ID = json.load(open(f'{IN}/protocol.json'))['protocol_id']
CONDS = json.load(open(f'{IN}/protocol.json'))['protocol']['conditions']
N2 = {'name': 'R4-N2', 'version': '1.0', 'n0_id': N0_ID, 'model': MODEL, 'splits': SPLITS, 'max_epochs': MAX_EPOCHS, 'patience': PATIENCE,
      'input': 'N0 segments 4 s x all channels at 250 Hz, original reference, training-fold robust per-channel standardisation (median/MAD)',
      'subject_decision': 'mean segment probability >= 0.5', 'occlusion_bands': {'delta': [0.5, 4], 'theta': [4, 8], 'alpha': [8, 13], 'beta': [13, 30], 'gamma': [30, 45]}}
if MODEL == 'GCTNet': N2['gctnet'] = 'Wang 2024 settings (Adam 1e-2, batch 128, CE + 0.2 SupCon tau 0.07, PLV threshold 0.5); input resampled to 100 Hz (4-s segments, 400 samples); heads 4, token dim 56, learnable positions (not stated in the paper); early stopping as the other models'
if MODEL == 'SVM': N2['svm'] = ('relative band power (0.5-4, 4-8, 8-13, 13-30, 30-45 Hz over 0.5-45 Hz) per channel + alpha asymmetry (R-L)/(R+L) of homologous pairs; '
                                  'RBF SVC, class_weight balanced, C in {0.1,1,10,100} x gamma in {0.1,1,10}/n_features by inner 3-fold CV (subject-grouped; <=20 segments per subject), '
                                  'probability = logistic of the decision value')
N2_ID = hashlib.sha1(json.dumps(N2, sort_keys=True).encode()).hexdigest()[:10]   # run id stored in every result file
os.makedirs(f'{OUT}/runs', exist_ok=True)
json.dump(N2 | {'n2_id': N2_ID}, open(f'{OUT}/n2_protocol_{MODEL}.json', 'w'), indent=1)
print('model', MODEL, '| run id', N2_ID, '| protocol id', N0_ID, '| input', IN)

# ---------------- task list and runs ----------------
tasks = []
for ds in DATASETS:
    for c in CONDS[ds]:
        for split, seeds in SPLITS.items():
            for seed in seeds:
                for fold in (range(2) if QUICK else range(5 if split == 'perm' else 10)):
                    tasks.append({'ds': ds, 'c': c, 'split': split, 'fold': fold, 'seed': seed})
json.dump(tasks, open(f'{OUT}/tasks_{MODEL}.json', 'w'))
cfg = {'in': IN, 'out': OUT, 'model': MODEL, 'max_epochs': MAX_EPOCHS, 'patience': PATIENCE, 'n0_id': N0_ID, 'n2_id': N2_ID, 'n_jobs': 2}
if QUICK: cfg['batch_cap'] = 8   # synthetic smoke test on CPU only
json.dump(cfg, open(f'{OUT}/cfg_{MODEL}.json', 'w'))
path = lambda t: f"{OUT}/runs/{MODEL}/{t['split']}/{t['ds']}_{t['c']}_f{t['fold']}_s{t['seed']}"
NW = 2 if MODEL == 'SVM' else (1 if QUICK else n_workers(CFG))
run_workers('shortcut_eeg.benchmark_worker', f'{OUT}/cfg_{MODEL}.json', tasks, path, NW, OUT, log_name='worker{w}_' + MODEL + '.log', quick=QUICK)

# ---------------- summary (subject level; full statistics in step 5) ----------------
# Accuracy per seed = over all test subjects of the 10 (or 5) folds. Occlusion rows give the subject accuracy with one band removed.
rows = []
for f in sorted(glob.glob(f'{OUT}/runs/{MODEL}/*/*.npz')):
    z = np.load(f, allow_pickle=True)
    if str(z['n2_id']) != N2_ID: continue
    base = {'split': str(z['split']), 'ds': str(z['ds']), 'cond': str(z['cond']), 'seed': int(z['seed']), 'fold': int(z['fold'])}
    seg_subj = z['seg_subject']; ids = z['subj_ids']
    for b in ['none', 'delta', 'theta', 'alpha', 'beta', 'gamma']:
        p = z[f'p_{b}']; ps = np.array([p[seg_subj == s].mean() for s in ids])
        rows += [dict(base, band_removed=b, sid=s, label=int(l), p=float(q)) for s, l, q in zip(ids, z['subj_label'], ps)]
    rows.append(dict(base, band_removed='_seg', sid='', label=-1, p=float(((z['p_none'] >= .5) == z['seg_label']).mean())))
R = pd.DataFrame(rows)
subj = R[R.band_removed != '_seg'].copy(); subj['correct'] = (subj.p >= .5) == subj.label
subj.to_csv(f'{OUT}/subject_predictions_{MODEL}.csv', index=False)
acc = subj.groupby(['split', 'ds', 'cond', 'band_removed', 'seed']).correct.mean().reset_index()
tab = acc.groupby(['split', 'ds', 'cond', 'band_removed']).correct.agg(['mean', 'std', 'count']).round(3).reset_index()
tab.insert(0, 'model', MODEL); tab.insert(0, 'n2_id', N2_ID); tab.to_csv(f'{OUT}/summary_{MODEL}.csv', index=False)
seg = R[R.band_removed == '_seg'].groupby(['split', 'ds', 'cond']).p.mean().round(3).rename('segment_acc_mean_over_folds')
print(tab[tab.band_removed == 'none'].drop(columns=['n2_id']).to_string(index=False)); print(seg.to_string())
piv = tab.pivot_table(index=['split', 'ds', 'cond'], columns='band_removed', values='mean'); print('\nsubject accuracy with one band removed'); print(piv.round(3).to_string())
