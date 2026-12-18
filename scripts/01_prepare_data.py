"""Step 1: read the three datasets, apply the common preprocessing and build the cohorts and the subject-wise folds.

Usage:
    python scripts/01_prepare_data.py --config config.yaml

Reads HUSM (NEMAR nm000114, BIDS), MODMA (128-channel resting EEG, .mat) and PRED+CT (OpenNeuro ds003478, run-01) from the
paths in the configuration, and writes to <output>/01_data:
    seg/<dataset>/<condition>/<subject>.npz   4-s segments after preprocessing
    psd/<dataset>/<condition>/<subject>.npz   spectrum at the native sampling rate (spectral audit)
    tables/cohort_<dataset>.csv, tables/duplicates.csv, meta__<dataset>.npz (subject-wise folds), channels.json, protocol.json
Runs on CPU and is resumable: finished recordings are skipped. Every saved file carries the protocol id.

Privacy: HUSM EDF headers are read only for technical fields (sampling rate, channel labels, length, stored signals).
Recording dates are reduced to the year (HUSM, from the public NEMAR scans.tsv) or half-year (MODMA, from the file names);
these are stored only in the cohort tables, which stay local and are not part of the shared results.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, 'src'))
from shortcut_eeg.config import DATASETS, load_config, parser, step_dir  # noqa: E402

args = parser(__doc__.splitlines()[0]).parse_args()
CFG = load_config(args.config)
DATA = {k: CFG['data'][k] for k in DATASETS}
OUT = step_dir(CFG, 'data')
for k, p in DATA.items():
    if not os.path.isdir(p):
        sys.exit(f'{k}: folder {p} not found; set data.{k} in {args.config}')

# PRED+CT trigger codes (Depression_Rest.m and Convert2BIDS_PLCortDepression_REST.m in the dataset's code/ folder):
# 1, 3, 5 (every 500 ms) and 11, 13, 15 (every 2000 ms) = eyes closed; 2, 4, 6 and 12, 14, 16 = eyes open; 17 = start/finish.
# Code 1x marks the x-th one-minute block of that condition, so each block = one 2000-ms code with its 500-ms partner.
PREDCT_EVENT_MAP = {**{c: 'EC' for c in ['1', '3', '5', '11', '13', '15']}, **{c: 'EO' for c in ['2', '4', '6', '12', '14', '16']}}
MODMA_SFREQ = 250.0          # MODMA resting EEG sampling rate (dataset documentation); checked by length in the inspection step


# ================= Protocol =================
# ---------------- protocol (its hash is the protocol id stored in every output) ----------------
import json, hashlib
PROTOCOL = {
    'name': 'R4', 'version': '1.2', 'date': '2026-12-14',
    'band_hz': [0.5, 45.0], 'hp_transition_hz': 0.25, 'lp_transition_hz': 5.0, 'detrend': 'linear per channel before filtering', 'fs': 250, 'seg_s': 4, 'overlap': 0,
    'reference_model_input': 'original', 'reference_cross_dataset': 'CAR over 19 common channels',
    'initial_crop_s': 0, 'amplitude_rejection': None, 'flat_uv': 0.1, 'min_segments_per_condition': 5,
    'conditions': {'HUSM': ['EC', 'EO'], 'MODMA': ['EC'], 'PREDCT': ['EC', 'EO']},
    'predct_label': 'BDI<=7 -> 0 (low), BDI>=13 -> 1 (high); sub-038 excluded; run-01 only',
    'predct_blocks': 'block = 2000-ms code 11..16 with its 500-ms partner 1..6; from first trigger to last trigger + 0.5 s, split at gaps > 5 s; odd = EC, even = EO',
    'husm_source': 'NEMAR nm000114 BIDS; HS15 EO run-1',
    'folds': {'k': 10, 'split_seed': 2026, 'val_frac_per_class': 0.10, 'val_rng': 'default_rng(2026 + 100*fold)', 'k_perm': 5},
    'psd': {'welch_s': 2.0, 'refs': ['orig', 'car', 'csd'], 'line_hz': {'HUSM': 50, 'MODMA': 50, 'PREDCT': 60}},
}
PROTOCOL_ID = hashlib.sha1(json.dumps(PROTOCOL, sort_keys=True).encode()).hexdigest()[:10]
print('protocol_id =', PROTOCOL_ID)

# ================= Imports and output folders =================
import re, glob, time, warnings
import mne
import numpy as np, pandas as pd, scipy.io, scipy.signal
mne.set_log_level('ERROR'); warnings.filterwarnings('ignore', category=RuntimeWarning)
FS = PROTOCOL['fs']; SEG = FS * PROTOCOL['seg_s']; FLAT_UV = PROTOCOL['flat_uv']
for sub in ['inspect', 'seg', 'psd', 'tables']:
    os.makedirs(f'{OUT}/{sub}', exist_ok=True)
json.dump({'protocol': PROTOCOL, 'protocol_id': PROTOCOL_ID}, open(f'{OUT}/protocol.json', 'w'), indent=1)
print('mne', mne.__version__, '| numpy', np.__version__)

# ================= Helpers: preprocessing and spectral audit =================
def half_year(y, m):
    return f'{int(y)}-H{1 if int(m) <= 6 else 2}'

def save_npz(path, **kw):
    tmp = path + '.tmp.npz'
    np.savez(tmp, protocol_id=PROTOCOL_ID, **kw); os.replace(tmp, path)

def preprocess(data_uv, sfreq, blocks):
    # data_uv: (C, T) in microvolt, original reference, native rate. blocks: [(start_s, end_s)] of one condition.
    x = scipy.signal.detrend(data_uv.astype(np.float64), axis=1, type='linear')      # removes DC offset and linear drift
    x = mne.filter.filter_data(x, sfreq, PROTOCOL['band_hz'][0], PROTOCOL['band_hz'][1], method='fir', phase='zero',
                               l_trans_bandwidth=PROTOCOL['hp_transition_hz'], h_trans_bandwidth=PROTOCOL['lp_transition_hz'], verbose=False)
    # low-pass transition 45-50 Hz: stop band starts at 50 Hz, so 50/60 Hz line noise is removed without a notch
    if abs(sfreq - FS) > 1e-6:
        x = mne.filter.resample(x, up=FS, down=sfreq, verbose=False)
    segs = []
    for a, b in blocks:
        i0, i1 = int(round(a * FS)), min(int(round(b * FS)), x.shape[1])
        for k in range((i1 - i0) // SEG):
            segs.append(x[:, i0 + k * SEG: i0 + (k + 1) * SEG])
    if not segs:
        return np.zeros((0, x.shape[0], SEG), np.float32), np.zeros(0), np.zeros(0, bool)
    X = np.stack(segs).astype(np.float32)                       # (n_seg, C, 1000)
    p2p = (X.max(-1) - X.min(-1)).max(1)                        # largest peak-to-peak over channels, per segment
    flat = (X.std(-1) < FLAT_UV).all(1)                         # whole segment flat = broken data
    return X, p2p, flat

def line_ratio(data_uv, sfreq, blocks, line_hz):
    # line-noise power (line +-1 Hz) over EEG power 1-45 Hz, per channel, before any notch or low-pass (raw, detrended)
    x = scipy.signal.detrend(data_uv.astype(np.float64), axis=1, type='linear'); nper = int(2 * sfreq); acc, w = 0, 0
    for a, b in blocks:
        seg = x[:, int(a * sfreq): int(b * sfreq)]
        if seg.shape[1] < nper: continue
        f, p = scipy.signal.welch(seg, sfreq, nperseg=nper); acc = acc + p * seg.shape[1]; w += seg.shape[1]
    p = acc / w
    return (p[:, abs(f - line_hz) <= 1].sum(1) / p[:, (f >= 1) & (f <= 45)].sum(1)).astype(np.float32)

NOPOS = {}   # channels without a scalp position, per dataset (printed once)

def psd_audit(data_uv, sfreq, blocks, line_hz, ch_names, montage_name, file_pos=None, ds=''):
    # spectral audit at native rate: high-pass 0.5 Hz, notch at line frequency and harmonics; refs orig / CAR / CSD
    x = scipy.signal.detrend(data_uv.astype(np.float64), axis=1, type='linear')
    x = mne.filter.filter_data(x, sfreq, 0.5, None, l_trans_bandwidth=PROTOCOL['hp_transition_hz'], verbose=False)
    harm = np.arange(line_hz, sfreq / 2 - 1, line_hz)
    if harm.size:
        x = mne.filter.notch_filter(x, sfreq, harm, verbose=False)
    refs = {'orig': x, 'car': x - x.mean(0, keepdims=True)}
    try:
        raw = mne.io.RawArray(x * 1e-6, mne.create_info(ch_names, sfreq, 'eeg'), verbose=False)
        raw.set_montage(mne.channels.make_standard_montage(montage_name), match_case=False, on_missing='ignore')
        for ch in raw.info['chs']:   # positions stored in the recording file, where the standard montage has none
            p = (file_pos or {}).get(ch['ch_name'])
            if p is not None and not (np.isfinite(ch['loc'][:3]).all() and np.abs(ch['loc'][:3]).sum() > 0):
                ch['loc'][:3] = p
        pos = np.array([ch['loc'][:3] for ch in raw.info['chs']])
        ok = np.isfinite(pos).all(1) & (np.abs(pos).sum(1) > 0)
        miss = [n for n, o in zip(ch_names, ok) if not o]
        if miss and ds not in NOPOS:
            NOPOS[ds] = miss; print(f'   [{ds}] no scalp position, left out of CSD (NaN):', miss)
        csd = np.full_like(x, np.nan)
        csd[ok] = mne.preprocessing.compute_current_source_density(raw.copy().pick(np.where(ok)[0])).get_data() * 1e6
        refs['csd'] = csd
    except (ValueError, RuntimeError) as e:
        refs['csd'] = None; print(f'   [csd skipped] {type(e).__name__}: {str(e)[:80]}')
    nper = int(PROTOCOL['psd']['welch_s'] * sfreq)
    out, freqs = [], None
    for r in ['orig', 'car', 'csd']:
        if refs[r] is None:
            out.append(None); continue
        acc, wsum = 0, 0
        for a, b in blocks:
            seg = refs[r][:, int(a * sfreq): int(b * sfreq)]
            if seg.shape[1] < nper: continue
            freqs, p = scipy.signal.welch(seg, sfreq, nperseg=nper)
            acc = acc + p * seg.shape[1]; wsum += seg.shape[1]
        out.append(acc / wsum if wsum else None)
    shape = next(o.shape for o in out if o is not None)
    psd = np.stack([o if o is not None else np.full(shape, np.nan) for o in out]).astype(np.float32)   # (3, C, F)
    return freqs.astype(np.float32), psd

# ================= Dataset readers =================
# ---------------- HUSM (NEMAR BIDS) ----------------
H19 = ['Fp1','Fp2','F7','F3','Fz','F4','F8','T3','C3','Cz','C4','T4','T5','P3','Pz','P4','T6','O1','O2']

def husm_list():
    root = DATA['HUSM']
    subs = [d for d in os.listdir(root) if re.fullmatch(r'sub-(HS|MDDS)\d+', d)]
    key = lambda s: (0 if s.startswith('sub-HS') else 1, int(re.findall(r'\d+', s)[0]))
    rows = []
    for s in sorted(subs, key=key):
        scans = f'{root}/{s}/{s}_scans.tsv'
        acq = pd.read_csv(scans, sep='\t') if os.path.exists(scans) else pd.DataFrame(columns=['filename', 'acq_time'])
        files = {}
        for cond, task in [('EC', 'eyesClosed'), ('EO', 'eyesOpen')]:
            fs = sorted(glob.glob(f'{root}/{s}/eeg/{s}_task-{task}*_eeg.edf'))
            if len(fs) > 1:
                fs = [f for f in fs if 'run-1' in f] or fs[:1]          # HS15 EO -> run-1
            if fs:
                hit = acq[acq['filename'].astype(str).str.endswith(os.path.basename(fs[0]))]
                year = str(hit['acq_time'].iloc[0])[:4] if len(hit) else 'na'
                files[cond] = (fs[0], year)
        rows.append({'sid': s, 'label': 0 if s.startswith('sub-HS') else 1, 'files': files})
    return rows

def _clean(n):
    # 'EEG Fp1-LE' -> 'fp1'; 'Fp1' -> 'fp1'; bipolar 'A2-A1' -> 'a2' (never one of the 19)
    return re.sub(r'^(EEG|EOG)\s*', '', str(n).strip(), flags=re.I).split('-')[0].strip().lower()

def husm_read(path):
    raw = mne.io.read_raw_edf(path, preload=True, verbose='ERROR')      # technical fields only
    names = raw.ch_names; low = [_clean(n) for n in names]
    if not all(c.lower() in low for c in H19):                         # fall back to the BIDS channels.tsv names (same order)
        tsv = path.replace('_eeg.edf', '_channels.tsv')
        if os.path.exists(tsv):
            tn = pd.read_csv(tsv, sep='\t')['name'].astype(str).tolist()
            if len(tn) == len(names):
                low = [_clean(n) for n in tn]
    missing = [c for c in H19 if c.lower() not in low]
    if missing:
        raise ValueError(f'HUSM channels not found {missing} in {os.path.basename(path)}; labels = {names}')
    picks = [low.index(c.lower()) for c in H19]
    data = raw.get_data(picks=picks) * 1e6
    return data, raw.info['sfreq'], H19, {'n_signals': len(names), 'duration_s': raw.n_times / raw.info['sfreq']}

# ---------------- MODMA (.mat + xlsx) ----------------
def modma_info():
    x = [f for f in glob.glob(f"{DATA['MODMA']}/*.xls*")][0]
    df = pd.read_excel(x)
    df.columns = [str(c).strip().lower() for c in df.columns]
    idc = [c for c in df.columns if 'subject' in c][0]; tc = [c for c in df.columns if c.startswith('type')][0]
    df = df[pd.to_numeric(df[idc], errors='coerce').notna()].copy()
    df['sid'] = df[idc].astype(float).astype(int).astype(str).str.zfill(8)
    df['label'] = df[tc].astype(str).str.strip().str.upper().map({'MDD': 1, 'HC': 0})
    keep = {'sid': 'sid', 'label': 'label'}
    for c in df.columns:
        for key, name in [('age', 'age'), ('gender', 'sex'), ('education', 'education_y'), ('phq', 'phq9')]:
            if c.startswith(key): keep[c] = name
    return df[list(keep)].rename(columns=keep)

def modma_list():
    info = modma_info().set_index('sid')
    rows = []
    for f in sorted(glob.glob(f"{DATA['MODMA']}/*.mat")):
        b = os.path.basename(f); sid = re.match(r'(\d{8})', b).group(1)
        d = re.search(r'(20\d{2})[-_. ]?(\d{2})[-_. ]?(\d{2})', b[8:])
        period = half_year(d.group(1), d.group(2)) if d else 'na'
        lab = info['label'].get(sid, np.nan)
        rows.append({'sid': sid, 'label': lab, 'files': {'EC': (f, period)}})
    rows.sort(key=lambda r: int(r['sid']))
    return rows, info

def load_mat_array(path):
    try:
        m = scipy.io.loadmat(path)
        arrs = [v for k, v in m.items() if not k.startswith('__') and isinstance(v, np.ndarray) and v.ndim == 2 and v.dtype.kind in 'fiu']
    except (NotImplementedError, ValueError):
        import h5py
        with h5py.File(path, 'r') as h:
            arrs = [np.array(h[k]) for k in h.keys() if getattr(h[k], 'ndim', 0) == 2]
    a = max(arrs, key=lambda v: v.size).astype(np.float64)
    return a if a.shape[0] < a.shape[1] else a.T

def modma_read(path):
    a = load_mat_array(path)                                  # (129 or 128, T)
    if np.median(np.abs(a)) < 1e-2:                           # stored in volts
        a = a * 1e6
    data = a[:128]
    names = [f'E{i}' for i in range(1, 129)]
    return data, MODMA_SFREQ, names, {'n_signals': a.shape[0], 'duration_s': a.shape[1] / MODMA_SFREQ}

# ---------------- PRED+CT (ds003478 BIDS EEGLAB) ----------------
PDROP = {'HEOG', 'VEOG', 'EKG', 'ECG', 'M1', 'M2', 'CB1', 'CB2'}

def predct_list():
    root = DATA['PREDCT']
    part = pd.read_csv(f'{root}/participants.tsv', sep='\t')
    rows = []
    for _, r in part.iterrows():
        s = r['participant_id']; bdi = pd.to_numeric(r.get('BDI'), errors='coerce')
        invalid = 'INVALID' in str(r.get('SCID_notes', '')).upper() or s == 'sub-038'
        lab = np.nan if (invalid or np.isnan(bdi)) else (0 if bdi <= 7 else (1 if bdi >= 13 else np.nan))
        f = glob.glob(f'{root}/{s}/eeg/{s}_task-Rest_run-01_eeg.set')
        rows.append({'sid': s, 'label': lab, 'files': {'RUN': (f[0], '2008-2010')} if f else {},
                     'age': r.get('age'), 'sex': r.get('sex'), 'bdi': bdi, 'stai': r.get('STAI'), 'scid': r.get('SCID')})
    return rows

def predct_events(set_path):
    ev = pd.read_csv(set_path.replace('_eeg.set', '_events.tsv'), sep='\t')
    col = 'value' if 'value' in ev.columns else ('trial_type' if 'trial_type' in ev.columns else ev.columns[-1])
    ev['code'] = ev[col].astype(str).str.strip()
    return ev

def predct_blocks(ev, duration, emap):
    # one block per 2000-ms code (11..16) together with its 500-ms partner (1..6): first trigger -> last trigger + 0.5 s
    blocks = {'EC': [], 'EO': []}
    for c in ['11', '12', '13', '14', '15', '16']:
        on = np.sort(ev.loc[ev['code'].isin([c, str(int(c) - 10)]), 'onset'].astype(float).values)
        if not len(on):
            continue
        # a code can recur later in the file (block restarted): split its triggers at gaps > 5 s, one block per run
        for run in np.split(on, np.where(np.diff(on) > 5.0)[0] + 1):
            blocks[emap[c]].append((float(run[0]), float(min(run[-1] + 0.5, duration))))
    for k in blocks:
        blocks[k].sort()
    return blocks

def predct_read(path):
    raw = mne.io.read_raw_eeglab(path, preload=True, verbose='ERROR')
    picks = [i for i, n in enumerate(raw.ch_names) if n.upper() not in PDROP]
    names = [raw.ch_names[i] for i in picks]
    fpos = {raw.ch_names[i]: raw.info['chs'][i]['loc'][:3].copy() for i in picks
            if np.isfinite(raw.info['chs'][i]['loc'][:3]).all() and np.abs(raw.info['chs'][i]['loc'][:3]).sum() > 0}
    return raw.get_data(picks=picks) * 1e6, raw.info['sfreq'], names, {'n_signals': len(raw.ch_names), 'duration_s': raw.n_times / raw.info['sfreq'], 'file_pos': fpos}

# ================= Inspection (printed and saved before anything is processed) =================
husm_rows = husm_list(); modma_rows, modma_inf = modma_list(); predct_rows = predct_list()

def inspect_all():
    rep = {}
    d, sf, names, meta = husm_read(next(iter(husm_rows[0]['files'].values()))[0])
    rep['HUSM'] = {'n_subject_folders': len(husm_rows), 'sfreq': sf, 'example_n_signals': meta['n_signals'],
                   'with_EC_and_EO': sum(1 for r in husm_rows if {'EC', 'EO'} <= set(r['files'])),
                   'median_abs_uV': float(np.median(np.abs(d)))}
    a = load_mat_array(modma_rows[0]['files']['EC'][0])
    rep['MODMA'] = {'n_files': len(modma_rows), 'array_shape_example': list(a.shape), 'median_abs_raw': float(np.median(np.abs(a))),
                    'duration_s_at_250Hz': a.shape[1] / MODMA_SFREQ,
                    'ids_without_info': [r['sid'] for r in modma_rows if not r['label'] in (0, 1)],
                    'files_with_period_parsed': sum(1 for r in modma_rows if r['files']['EC'][1] != 'na'),
                    'filename_pattern_example': re.sub(r'\d', '#', os.path.basename(modma_rows[0]['files']['EC'][0])),
                    'info_ids_without_file': sorted(set(modma_inf.index) - {r['sid'] for r in modma_rows})}
    pr = [r for r in predct_rows if r['files']]
    raw = mne.io.read_raw_eeglab(pr[0]['files']['RUN'][0], preload=False, verbose='ERROR')
    codes = {}
    for r in pr[:10]:
        ev = predct_events(r['files']['RUN'][0])
        for c, n in ev['code'].value_counts().items():
            codes[c] = codes.get(c, 0) + int(n)
    rep['PREDCT'] = {'n_participants': len(predct_rows), 'with_run01': len(pr), 'sfreq': raw.info['sfreq'], 'n_channels': len(raw.ch_names),
                     'label_counts': pd.Series([r['label'] for r in predct_rows]).value_counts(dropna=False).to_dict(),
                     'event_codes_first10': codes}
    json.dump(rep, open(f'{OUT}/inspect/inspect.json', 'w'), indent=1, default=str)
    for k, v in rep.items():
        print(k); [print('   ', kk, ':', vv) for kk, vv in v.items()]
    return rep

REP = inspect_all()
# PRED+CT block check on the first 10 recordings: 3 EC + 3 EO blocks of about one minute each, never overlapping
bl_rows = []
for r in [r for r in predct_rows if r['files']][:10]:
    p = r['files']['RUN'][0]; dur = mne.io.read_raw_eeglab(p, preload=False, verbose='ERROR').n_times / REP['PREDCT']['sfreq']
    b = predct_blocks(predct_events(p), dur, PREDCT_EVENT_MAP)
    allb = sorted(b['EC'] + b['EO']); overlap = any(allb[i][1] > allb[i + 1][0] for i in range(len(allb) - 1))
    order = ''.join('C' if x in b['EC'] else 'O' for x in allb)
    bl_rows.append({'sid': r['sid'], 'order': order, 'n_EC': len(b['EC']), 'n_EO': len(b['EO']),
                    'EC_s': round(sum(e - a for a, e in b['EC']), 1), 'EO_s': round(sum(e - a for a, e in b['EO']), 1), 'overlap': overlap})
bl = pd.DataFrame(bl_rows); print('\nPRED+CT blocks (first 10 recordings)'); print(bl.to_string(index=False))
REP['PREDCT']['block_check_first10'] = bl.to_dict('records')
json.dump(REP, open(f'{OUT}/inspect/inspect.json', 'w'), indent=1, default=str)
assert not bl['overlap'].any(), 'PRED+CT blocks overlap: check the event codes'

# ================= Preprocess every recording (resumable) =================
def jobs():
    for r in husm_rows:
        for cond, (f, period) in r['files'].items():
            yield 'HUSM', r['sid'], r['label'], cond, f, period
    for r in modma_rows:
        if r['label'] in (0, 1):
            yield 'MODMA', r['sid'], r['label'], 'EC', r['files']['EC'][0], r['files']['EC'][1]
    for r in predct_rows:
        if r['files'] and r['label'] in (0, 1):
            yield 'PREDCT', r['sid'], r['label'], 'RUN', r['files']['RUN'][0], r['files']['RUN'][1]

READ = {'HUSM': husm_read, 'MODMA': modma_read, 'PREDCT': predct_read}
MONT = {'HUSM': 'standard_1020', 'MODMA': 'GSN-HydroCel-129', 'PREDCT': 'standard_1005'}
all_jobs = list(jobs()); n_done = 0; T_DS = {}; t0 = time.time()
print(len(all_jobs), 'recordings to process')
for ds, sid, lab, cond, path, period in all_jobs:
    conds = ['EC', 'EO'] if cond == 'RUN' else [cond]
    outs = [f'{OUT}/seg/{ds}/{c}/{sid}.npz' for c in conds]
    if all(os.path.exists(o) and str(np.load(o)['protocol_id']) == PROTOCOL_ID for o in outs):
        continue
    ts = time.time()
    data, sf, names, meta = READ[ds](path)
    if cond == 'RUN':
        blocks = predct_blocks(predct_events(path), meta['duration_s'], PREDCT_EVENT_MAP)
        allb = sorted(blocks['EC'] + blocks['EO'])
        if any(allb[i][1] > allb[i + 1][0] for i in range(len(allb) - 1)) or any(e - a > 90 for a, e in allb):
            print(f'   [{sid}] check blocks: overlap or block > 90 s', [(round(a), round(e)) for a, e in allb])
    else:
        blocks = {cond: [(0.0, meta['duration_s'])]}
    bad_ch = [names[i] for i in np.where(data.std(1) < FLAT_UV)[0]]
    for c in conds:
        X, p2p, flat = preprocess(data, sf, blocks[c])
        freqs, psd = psd_audit(data, sf, blocks[c], PROTOCOL['psd']['line_hz'][ds], names, MONT[ds], meta.get('file_pos'), ds)
        os.makedirs(f'{OUT}/seg/{ds}/{c}', exist_ok=True); os.makedirs(f'{OUT}/psd/{ds}/{c}', exist_ok=True)
        save_npz(f'{OUT}/seg/{ds}/{c}/{sid}.npz', X=X, p2p=p2p, flat=flat, label=lab, ch_names=np.array(names),
                 sfreq_native=sf, n_signals=meta['n_signals'], duration_s=meta['duration_s'], period=period,
                 bad_channels=np.array(bad_ch), block_s=np.array(blocks[c], float))
        save_npz(f'{OUT}/psd/{ds}/{c}/{sid}.npz', line_ratio=line_ratio(data, sf, blocks[c], PROTOCOL['psd']['line_hz'][ds]), freqs=freqs, psd=psd, refs=np.array(PROTOCOL['psd']['refs']), ch_names=np.array(names))
    n_done += 1
    if ds not in T_DS:   # projection per dataset: recordings differ in rate, channels and length
        T_DS[ds] = time.time() - ts; n_ds = sum(1 for j in all_jobs if j[0] == ds)
        print(f'[{ds}] first recording {T_DS[ds]:.1f} s -> ~{T_DS[ds] * n_ds / 60:.1f} min for its {n_ds} recordings')
    if n_done % 20 == 0:
        print(f'  {n_done} processed, {(time.time() - t0) / 60:.1f} min')
print(f'done: {n_done} new recordings in {(time.time() - t0) / 60:.1f} min')

# ================= Cohort, retention and documented covariates =================
def cohort(ds):
    rows = {'HUSM': husm_rows, 'MODMA': modma_rows, 'PREDCT': predct_rows}[ds]
    conds = PROTOCOL['conditions'][ds]; out = []
    for r in rows:
        rec = {'dataset': ds, 'sid': r['sid'], 'label': r['label']}
        reason = []
        if not r['label'] in (0, 1):
            reason.append('no valid label')
        for c in conds:
            f = f'{OUT}/seg/{ds}/{c}/{r["sid"]}.npz'
            if os.path.exists(f):
                z = np.load(f)
                n_ok = int((~z['flat']).sum())
                rec.update({f'n_seg_{c}': n_ok, f'n_flat_{c}': int(z['flat'].sum()), f'n_p2p_gt500_{c}': int((z['p2p'] > 500).sum()),
                            f'n_signals_{c}': int(z['n_signals']), f'n_bad_ch_{c}': len(z['bad_channels']), f'period_{c}': str(z['period'])})
                zp = f'{OUT}/psd/{ds}/{c}/{r["sid"]}.npz'
                if os.path.exists(zp):
                    rec[f'line_ratio_med_{c}'] = round(float(np.median(np.load(zp)['line_ratio'])), 4)
                rec[f'block_s_{c}'] = round(float(np.sum(np.diff(z['block_s'], axis=1))) if z['block_s'].size else 0.0, 1)
                if n_ok < PROTOCOL['min_segments_per_condition']:
                    reason.append(f'<{PROTOCOL["min_segments_per_condition"]} segments {c}')
            else:
                reason.append(f'no {c}')
        rec['included'] = not reason; rec['exclusion'] = '; '.join(reason)
        if len(conds) == 2 and all(os.path.exists(f'{OUT}/psd/{ds}/{c}/{r["sid"]}.npz') for c in conds):
            rec['alpha_occ_EC_over_EO'] = alpha_ratio(ds, r['sid'])
        for k in ['age', 'sex', 'bdi', 'stai', 'scid']:
            if k in r: rec[k] = r[k]
        out.append(rec)
    df = pd.DataFrame(out)
    if ds == 'MODMA':
        df = df.merge(modma_inf.drop(columns='label').reset_index(), on='sid', how='left')
    return df

def alpha_ratio(ds, sid):
    # occipital alpha (8-13 Hz, original reference) eyes closed / eyes open; expected > 1 when the EC/EO mapping is right
    a = {}
    for c in ['EC', 'EO']:
        z = np.load(f'{OUT}/psd/{ds}/{c}/{sid}.npz'); f = z['freqs']; nm = [n.upper() for n in z['ch_names']]
        occ = [i for i, n in enumerate(nm) if n in ('O1', 'O2', 'OZ')]
        a[c] = float(z['psd'][0][occ][:, (f >= 8) & (f <= 13)].mean())
    return round(a['EC'] / a['EO'], 3)

COH = {}
for ds in DATASETS:
    df = cohort(ds); df.insert(0, 'protocol_id', PROTOCOL_ID); COH[ds] = df
    df.to_csv(f'{OUT}/tables/cohort_{ds}.csv', index=False)
    inc = df[df.included]
    print(f'\n{ds}: included {len(inc)} (MDD/high {int((inc.label == 1).sum())}, HC/low {int((inc.label == 0).sum())}); excluded {len(df) - len(inc)}')
    for _, r in df[~df.included].iterrows():
        print('   excluded', r['sid'], '->', r['exclusion'])
    for c in PROTOCOL['conditions'][ds]:
        g = inc.groupby('label')
        print(f'   {c}: segments/subject mean by label', g[f'n_seg_{c}'].mean().round(1).to_dict(),
              '| segments >500 uV p2p (not removed) by label', g[f'n_p2p_gt500_{c}'].sum().to_dict(),
              '| stored signals by label', g[f'n_signals_{c}'].value_counts().to_dict())
    if 'alpha_occ_EC_over_EO' in df:
        ar = inc['alpha_occ_EC_over_EO']
        print(f'   EC/EO occipital alpha ratio: median {ar.median():.2f}; below 1 in {int((ar < 1).sum())}/{len(ar)} subjects',
              list(inc.loc[ar < 1, 'sid']))
        if ar.median() < 1:
            print('   >>> WARNING: median ratio < 1 -> EC/EO mapping is probably reversed')

# duplicate recordings: pairs of subjects whose spectra (original reference) are nearly identical
dup = []
for ds, df in COH.items():
    for c in PROTOCOL['conditions'][ds]:
        sids = [s for s in df.loc[df.included, 'sid'] if os.path.exists(f'{OUT}/psd/{ds}/{c}/{s}.npz')]
        V = np.stack([np.log10(np.load(f'{OUT}/psd/{ds}/{c}/{s}.npz')['psd'][0] + 1e-12).ravel() for s in sids])
        R = np.corrcoef(V)
        for i, j in zip(*np.where(np.triu(R, 1) > 0.9999)):
            dup.append({'dataset': ds, 'condition': c, 'sid_a': sids[i], 'sid_b': sids[j], 'r_logpsd': round(float(R[i, j]), 6),
                        'label_a': int(df.set_index('sid').loc[sids[i], 'label']), 'label_b': int(df.set_index('sid').loc[sids[j], 'label'])})
dup = pd.DataFrame(dup, columns=['dataset', 'condition', 'sid_a', 'sid_b', 'r_logpsd', 'label_a', 'label_b'])
dup.insert(0, 'protocol_id', PROTOCOL_ID); dup.to_csv(f'{OUT}/tables/duplicates.csv', index=False)
print('possible duplicate recordings (log-PSD r > 0.9999):' if len(dup) else 'no duplicate recordings found')
if len(dup): print(dup.to_string(index=False))

# ================= Subject-wise stratified folds (saved once, used by every model) =================
from sklearn.model_selection import StratifiedKFold

def make_folds(sids, labels, k):
    labels = np.asarray(labels, int); folds = []
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=PROTOCOL['folds']['split_seed'])
    for fold, (tr, te) in enumerate(skf.split(np.zeros(len(sids)), labels)):
        rng = np.random.default_rng(PROTOCOL['folds']['split_seed'] + 100 * fold); val = []
        for cls in (0, 1):
            idx = tr[labels[tr] == cls]
            n_val = max(1, int(round(PROTOCOL['folds']['val_frac_per_class'] * len(idx))))
            val += list(rng.choice(idx, n_val, replace=False))
        val = np.array(sorted(val)); trn = np.setdiff1d(tr, val)
        assert not (set(trn) & set(val)) and not (set(trn) & set(te)) and not (set(val) & set(te))
        folds.append({'train': trn, 'val': val, 'test': te})
    return folds

for ds, df in COH.items():
    inc = df[df.included].reset_index(drop=True)          # canonical order kept from the readers
    sids, labels = inc['sid'].values, inc['label'].astype(int).values
    f10 = make_folds(sids, labels, PROTOCOL['folds']['k']); f5 = make_folds(sids, labels, PROTOCOL['folds']['k_perm'])
    pack = {}
    for name, F in [('k10', f10), ('k5', f5)]:
        for i, f in enumerate(F):
            for part in ['train', 'val', 'test']:
                pack[f'{name}_f{i}_{part}'] = f[part]
    save_npz(f'{OUT}/meta__{ds}.npz', sids=sids, labels=labels, conditions=np.array(PROTOCOL['conditions'][ds]), **pack)
    tests = np.concatenate([f['test'] for f in f10])
    assert sorted(tests) == list(range(len(sids))), 'each subject must be tested exactly once'
    print(f'{ds}: {len(sids)} subjects, 10-fold test sizes {[len(f["test"]) for f in f10]}')

# ================= Common 19-channel map for the cross-dataset test =================
COMMON = ['Fp1','Fp2','F7','F3','Fz','F4','F8','T7','C3','Cz','C4','T8','P7','P3','Pz','P4','P8','O1','O2']
ALIAS = {'T7': 'T3', 'T8': 'T4', 'P7': 'T5', 'P8': 'T6'}
cmap = {'HUSM': [ALIAS.get(c, c) for c in COMMON], 'PREDCT': [c.upper() for c in COMMON]}
# MODMA: EGI 10-20 equivalents for HydroCel GSN 128 (verify against the EGI technical note before the cross-dataset test);
# the montage nearest neighbour is printed beside it as a check only
EGI = {'Fp1': 'E22', 'Fp2': 'E9', 'F7': 'E33', 'F3': 'E24', 'Fz': 'E11', 'F4': 'E124', 'F8': 'E122', 'T7': 'E45', 'C3': 'E36',
       'Cz': 'Cz', 'C4': 'E104', 'T8': 'E108', 'P7': 'E58', 'P3': 'E52', 'Pz': 'E62', 'P4': 'E92', 'P8': 'E96', 'O1': 'E70', 'O2': 'E83'}
std = mne.channels.make_standard_montage('standard_1020').get_positions()['ch_pos']
gsn = mne.channels.make_standard_montage('GSN-HydroCel-129').get_positions()['ch_pos']
gnames = [n for n in gsn if n.startswith('E') or n == 'Cz']; gpos = np.array([gsn[n] for n in gnames])
near, dist = [], []
for c in COMMON:
    dd = np.linalg.norm(gpos - std[c], axis=1); j = int(dd.argmin())
    near.append(gnames[j]); dist.append(round(float(dd[j]) * 1000, 1))
mod = [EGI[c] for c in COMMON]
cmap['MODMA'] = mod
json.dump({'protocol_id': PROTOCOL_ID, 'common': COMMON, 'map': cmap, 'modma_montage_nearest': dict(zip(COMMON, near)), 'modma_nearest_mm': dict(zip(COMMON, dist)),
           'note': 'MODMA Cz = recording reference (E129, zero signal); add a zero channel before CAR'},
          open(f'{OUT}/channels.json', 'w'), indent=1)
print(pd.DataFrame({'common': COMMON, 'HUSM': cmap['HUSM'], 'PREDCT': cmap['PREDCT'], 'MODMA (EGI table)': mod, 'montage nearest (check)': near, 'distance mm': dist}).to_string(index=False))

# ================= Summary =================
lines = [f'Step 1 (data) | protocol {PROTOCOL_ID}']
for ds, df in COH.items():
    inc = df[df.included]
    lines.append(f'{ds}: {len(inc)} included ({int((inc.label == 1).sum())} vs {int((inc.label == 0).sum())}), {len(df) - len(inc)} excluded')
open(f'{OUT}/summary.txt', 'w').write('\n'.join(lines)); print('\n'.join(lines))
