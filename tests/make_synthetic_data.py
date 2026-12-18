"""Writes a small synthetic copy of the three datasets (same file formats and layouts) and a configuration for it.

Used by tests/run_smoke_test.sh to run the whole pipeline on a CPU in a few minutes. The signals are noise with an alpha rhythm
that differs by group; the results mean nothing. One HUSM subject is a planted duplicate of another, one PRED+CT participant is
marked invalid and one HUSM patient has no eyes-closed recording, so the exclusion and duplicate checks have something to find.

Usage:
    python tests/make_synthetic_data.py <folder>      # writes <folder>/data/... and <folder>/config.yaml
"""
import os
import sys

import mne
import numpy as np
import pandas as pd
import scipy.io


def make_fake_data(DATA):
    import shutil
    rng = np.random.default_rng(0)
    for p in DATA.values():
        shutil.rmtree(p, ignore_errors=True)
    def sig(n_ch, sf, dur, mdd):
        t = np.arange(int(sf * dur)) / sf
        x = rng.normal(0, 8, (n_ch, t.size)) + (14 if mdd else 10) * np.sin(2 * np.pi * 10 * t + rng.uniform(0, 6, (n_ch, 1)))
        return x * 1e-6
    # HUSM (BIDS EDF)
    h19 = ['Fp1','F3','C3','P3','O1','F7','T3','T5','Fz','Fp2','F4','C4','P4','O2','F8','T4','T6','Cz','Pz']
    root = DATA['HUSM']
    for grp, n in [('HS', 12), ('MDDS', 13)]:
        for i in range(1, n + 1):
            s = f'sub-{grp}{i}'; os.makedirs(f'{root}/{s}/eeg', exist_ok=True)
            tasks = ['eyesClosed', 'eyesOpen'] if not (grp == 'MDDS' and i == 2) else ['eyesOpen']
            rows = []
            for task in tasks:
                runs = ['_run-1', '_run-2'] if (grp == 'HS' and i == 3 and task == 'eyesOpen') else ['']
                for r in runs:
                    names = [f'EEG {c}-LE' if i % 2 else c for c in h19] + ['EEG A2-A1', 'EEG 23A-23R'] + (['EEG 24A-24R'] if grp == 'HS' else [])
                    info = mne.create_info(names, 256., 'eeg')
                    x = sig(len(names), 256., 40, grp == 'MDDS')
                    if task == 'eyesClosed':   # eyes closed: extra occipital alpha
                        t = np.arange(x.shape[1]) / 256.; x[[names.index(n) for n in names if 'O1' in n or 'O2' in n]] += 25e-6 * np.sin(2 * np.pi * 10 * t)
                    raw = mne.io.RawArray(x, info)
                    fn = f'{s}_task-{task}{r}_eeg.edf'
                    mne.export.export_raw(f'{root}/{s}/eeg/{fn}', raw, fmt='edf', overwrite=True)
                    rows.append({'filename': f'eeg/{fn}', 'acq_time': ('2011' if grp == 'HS' and i < 3 else '2013') + '-05-01T10:00:00Z'})
            pd.DataFrame(rows).to_csv(f'{root}/{s}/{s}_scans.tsv', sep='\t', index=False)
            if s == 'sub-HS6':   # planted duplicate: HS6 = copy of HS5
                for fn in os.listdir(f'{root}/sub-HS5/eeg'):
                    shutil.copy(f'{root}/sub-HS5/eeg/{fn}', f'{root}/sub-HS6/eeg/{fn.replace("HS5", "HS6")}')
    # MODMA (.mat + xlsx)
    root = DATA['MODMA']; os.makedirs(root, exist_ok=True); info_rows = []
    for k, (sid, typ) in enumerate([(f'0201{j:04d}', 'MDD') for j in range(1, 13)] + [(f'0202{j:04d}', 'HC') for j in range(1, 7)] + [(f'0203{j:04d}', 'HC') for j in range(1, 7)]):
        x = sig(129, 250., 40, typ == 'MDD') * 1e6 + 5000 + 300 * np.sin(2 * np.pi * 0.05 * np.arange(10000) / 250.)[None] * rng.normal(1, .3, (129, 1)); x[:128] += 150 * np.sin(2 * np.pi * 50 * np.arange(10000) / 250.); x[128] = 0
        date = '20150616' if typ == 'MDD' else ('20150701' if sid.startswith('0202') else '20151105')
        scipy.io.savemat(f'{root}/{sid}rest {date} 1017..mat', {f'a{sid}rest': x.astype(np.float32)})
        info_rows.append({'subject id': int(sid), 'type': typ, 'age': 30 + k, 'gender': 'M', 'education（years）': 16, 'PHQ-9': 20 if typ == 'MDD' else 3})
    pd.DataFrame(info_rows).to_excel(f'{root}/subjects_information_EEG_128channels_resting_lanzhou_2015.xlsx', index=False)
    # PRED+CT (BIDS EEGLAB, 66 channels, alternating 60-s EO/EC blocks)
    root = DATA['PREDCT']; os.makedirs(root, exist_ok=True)
    p66 = ['FP1','FPZ','FP2','AF3','AF4','F7','F5','F3','F1','FZ','F2','F4','F6','F8','FT7','FC5','FC3','FC1','FCZ','FC2','FC4','FC6','FT8',
           'T7','C5','C3','C1','CZ','C2','C4','C6','T8','M1','TP7','CP5','CP3','CP1','CPZ','CP2','CP4','CP6','TP8','M2','P7','P5','P3','P1','PZ',
           'P2','P4','P6','P8','PO7','PO5','PO3','POZ','PO4','PO6','PO8','CB1','O1','OZ','O2','CB2','HEOG','VEOG']
    prow = []
    for i in range(1, 26):
        s = f'sub-{i:03d}'; os.makedirs(f'{root}/{s}/eeg', exist_ok=True)
        bdi = 25 if i % 2 else 2
        if i == 8: bdi = np.nan
        prow.append({'participant_id': s, 'Original_ID': 500 + i, 'sex': 1, 'age': 19, 'BDI': bdi, 'STAI': 40, 'SCID': 'No Interview',
                     'SCID_notes': 'INVALID PARTICIPANT' if i == 8 else 'n/a', 'HamD': np.nan})
        x = sig(66, 500., 200, bdi == 25); t = np.arange(x.shape[1]) / 500.
        order = 'OCCOCO' if i % 2 else 'COOCOC'; ev = [{'onset': 0.004, 'value': 'keyboard0'}, {'onset': 2.0, 'value': '17'}]
        k = {'C': 0, 'O': 0}
        for b, cnd in enumerate(order):
            a0 = 3.0 + 32.0 * b; base = (1 if cnd == 'C' else 2) + 2 * k[cnd]; k[cnd] += 1
            ev += [{'onset': round(a0 + 2.2 * j, 3), 'value': str(base + 10)} for j in range(13)]
            ev += [{'onset': round(a0 + 0.35 + 0.5 * j, 3), 'value': str(base)} for j in range(57)]
            ev += [{'onset': a0 + 10.1, 'value': 'keyboard0'}]
            if cnd == 'C':   # eyes closed: extra occipital alpha
                m = (t >= a0) & (t < a0 + 29.0); occ = [p66.index(n) for n in ['O1', 'OZ', 'O2', 'PO7', 'PO8']]
                x[np.ix_(occ, np.where(m)[0])] += 25e-6 * np.sin(2 * np.pi * 10 * t[m])
        raw = mne.io.RawArray(x, mne.create_info(p66, 500., 'eeg'))
        mne.export.export_raw(f'{root}/{s}/eeg/{s}_task-Rest_run-01_eeg.set', raw, fmt='eeglab', overwrite=True)
        ev = sorted(ev, key=lambda e: e['onset']); [e.update(duration='n/a', trial_type='x') for e in ev]
        pd.DataFrame(ev).to_csv(f'{root}/{s}/eeg/{s}_task-Rest_run-01_events.tsv', sep='\t', index=False)
    pd.DataFrame(prow).to_csv(f'{root}/participants.tsv', sep='\t', index=False, na_rep='NaN')
    print('fake data written')

if __name__ == '__main__':
    root = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else 'smoke_test')
    data = {k: os.path.join(root, 'data', k) for k in ['HUSM', 'MODMA', 'PREDCT']}
    make_fake_data(data)
    with open(os.path.join(root, 'config.yaml'), 'w') as fh:
        fh.write('data:\n' + ''.join(f'  {k}: {v}\n' for k, v in data.items()) + f'output: {os.path.join(root, "outputs")}\nquick: true\nworkers: 1\n')
    print('config written to', os.path.join(root, 'config.yaml'))
