"""Step 4: cross-dataset transfer. Train on all eyes-closed subjects of one dataset, test on every subject of another.

Usage:
    python scripts/04_cross_dataset.py --config config.yaml

Eyes closed (the only condition MODMA has), 19 common 10-20 channels (MODMA through the EGI map in channels.json; its Cz is the
recording reference, a zero channel), common average reference over the 19, then dataset-level robust scaling per channel
(median/MAD over all segments of that dataset; label-free). Each model is trained on all subjects of the source dataset
(10 % of the subjects of each class held out for early stopping; SVM: C and gamma by inner subject-grouped CV) and tested on
every subject of the target dataset. Six source-target pairs, one seed, models SVM, EEGNet and EEG Conformer. The labels differ by
dataset (HUSM, MODMA: MDD vs controls; PRED+CT: high vs low BDI). Resumable; results in <output>/04_cross_dataset.
"""
import glob
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, 'src'))
from shortcut_eeg.config import DATASETS, load_config, parser, step_dir  # noqa: E402
from shortcut_eeg.launcher import n_workers, run_workers  # noqa: E402

args = parser(__doc__.splitlines()[0]).parse_args()
CFG = load_config(args.config); QUICK = CFG['quick']
MODELS = ['SVM', 'EEGNet', 'EEGConformer']
PAIRS = [(a, b) for a in DATASETS for b in DATASETS if a != b]
MAX_EPOCHS, PATIENCE = (3, 2) if QUICK else (100, 20)
IN = step_dir(CFG, 'data'); OUT = step_dir(CFG, 'cross_dataset'); os.makedirs(f'{OUT}/runs', exist_ok=True)
N0_ID = json.load(open(f'{IN}/protocol.json'))['protocol_id']
N3 = {'name': 'R4-N3', 'version': '1.0', 'n0_id': N0_ID, 'cond': 'EC', 'channels': '19 common 10-20, CAR, dataset-level median/MAD scaling',
      'max_epochs': MAX_EPOCHS, 'patience': PATIENCE, 'val': '10 % of source subjects per class, default_rng(2026)', 'seed': 0}
N3_ID = hashlib.sha1(json.dumps(N3, sort_keys=True).encode()).hexdigest()[:10]   # run id stored in every result file
json.dump(N3 | {'n3_id': N3_ID}, open(f'{OUT}/n3_protocol.json', 'w'), indent=1)
print('run id', N3_ID, '| protocol id', N0_ID, '| input', IN)

# ---------------- runs ----------------
tasks = [{'model': m, 'src': a, 'tgt': b} for m in MODELS for a, b in PAIRS]
json.dump(tasks, open(f'{OUT}/tasks.json', 'w'))
cfg = {'in': IN, 'out': OUT, 'max_epochs': MAX_EPOCHS, 'patience': PATIENCE, 'n0_id': N0_ID, 'n3_id': N3_ID, 'n_jobs': 2}
if QUICK: cfg['batch_cap'] = 8
json.dump(cfg, open(f'{OUT}/cfg.json', 'w'))
path = lambda t: f"{OUT}/runs/{t['model']}_{t['src']}_to_{t['tgt']}"
NW = 1 if QUICK else n_workers(CFG)
run_workers('shortcut_eeg.transfer_worker', f'{OUT}/cfg.json', tasks, path, NW, OUT, quick=QUICK, max_restarts=20,
            show=('subject acc', 'failed'))

# ---------------- summary (subject level) ----------------
rows, preds = [], []
for f in sorted(glob.glob(f'{OUT}/runs/*.npz')):
    z = np.load(f, allow_pickle=True)
    if str(z['n3_id']) != N3_ID: continue
    y, p = z['subj_label'], z['subj_p']
    rows.append({'model': str(z['model']), 'source': str(z['src']), 'target': str(z['tgt']), 'n_target': len(y), 'acc': round(float(((p >= .5) == y).mean()), 3),
                 'bal_acc': round(float(balanced_accuracy_score(y, p >= .5)), 3), 'auroc': round(float(roc_auc_score(y, p)), 3),
                 'share_pred_1': round(float((p >= .5).mean()), 3)})
    preds += [{'model': str(z['model']), 'source': str(z['src']), 'target': str(z['tgt']), 'sid': s, 'label': int(l), 'p': float(q)} for s, l, q in zip(z['subj_ids'], y, p)]
R = pd.DataFrame(rows); R.insert(0, 'n3_id', N3_ID); R.to_csv(f'{OUT}/summary_n3.csv', index=False); pd.DataFrame(preds).to_csv(f'{OUT}/subject_predictions_n3.csv', index=False)
print(R.drop(columns='n3_id').to_string(index=False))
