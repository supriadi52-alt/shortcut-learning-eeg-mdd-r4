"""Step 2: dataset analyses that need no trained model.

Usage:
    python scripts/02_dataset_analyses.py --config config.yaml

Reads the output of step 1 and writes tables and figures to <output>/02_dataset_analyses. Every analysis uses the subject as the unit
and runs for every dataset and condition:
    A  subject-level structure: ICC of band power, effective number of observations per subject, subject identification
    B  group-difference profile: Cohen's d per channel and 1-Hz bin (1-45 Hz), Benjamini-Hochberg over all cells
    C  non-brain variables: acquisition, line noise, artefact load, EMG/EOG proxies, alpha reactivity, demographics vs the label
    D  negative controls: logistic regression on non-brain variables only, on the step-1 folds, against EEG band power
    E  signal identity check of the recording pairs flagged in step 1 (sample by sample, with a lag search)
    F  recording bandwidth (roll-off) and line noise per subject; technical EDF filter fields of HUSM
CPU only. Features are cached per dataset and condition.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, 'src'))
from shortcut_eeg.config import load_config, parser, step_dir  # noqa: E402

args = parser(__doc__.splitlines()[0]).parse_args()
CFG = load_config(args.config)


# ================= 1. Settings =================
import glob, json, time, hashlib
import numpy as np, pandas as pd, scipy.signal, scipy.stats
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

QUICK = CFG['quick']                             # fewer resamples, synthetic smoke test only
IN = step_dir(CFG, 'data')                       # output of step 1
OUT = step_dir(CFG, 'dataset_analyses')
N_BOOT = 200 if QUICK else 2000
N_PERM = 20 if QUICK else 200
print('step 1 output:', IN)
N0 = json.load(open(f'{IN}/protocol.json')); N0_ID = N0['protocol_id']; COHORT_ID = N0.get('cohort_id', 'base')
N1 = {'name': 'R4-N1', 'version': '1.0', 'n0_protocol_id': N0_ID,
      'features': 'Welch 2 s (nperseg 500 at 250 Hz) per 4-s segment, log10 power averaged in 1-Hz bins 1-45 Hz; references orig and CAR',
      'bands': {'delta': [1, 4], 'theta': [4, 8], 'alpha': [8, 13], 'beta': [13, 30], 'gamma': [30, 45]},
      'icc': 'one-way random effects ICC(1) on segment log band power per channel', 'ident': 'first half vs second half of segments, nearest subject by correlation of z-scored log-power vectors',
      'effect': 'Cohen d (label 1 - label 0) on subject-mean log power; Welch t; BH-FDR 0.05 over channel x bin per dataset x condition x reference',
      'assoc': 'AUROC of each variable for the label with bootstrap CI over subjects; Mann-Whitney / Fisher / chi2; BH-FDR over variables per dataset x condition',
      'negctrl': 'L2 logistic regression C=1, standardisation fitted on training subjects, N0 10-fold (train+val), subject AUROC; label-permutation p',
      'identity': 'segments of flagged pairs: lag search by cross-correlation of channel-0 signal, max abs difference at best lag over all channels; identical if < 1e-3 uV',
      'n_boot': N_BOOT, 'n_perm': N_PERM, 'seed': 2026}
if COHORT_ID != 'base': N1['cohort_id'] = COHORT_ID
N1_ID = hashlib.sha1(json.dumps(N1, sort_keys=True).encode()).hexdigest()[:10]
for d in ['feat', 'tables', 'figures']:
    os.makedirs(f'{OUT}/{d}', exist_ok=True)
json.dump({'n1': N1, 'n1_id': N1_ID}, open(f'{OUT}/n1_protocol.json', 'w'), indent=1)
DATASETS = ['HUSM', 'MODMA', 'PREDCT']; CONDS = N0['protocol']['conditions']
CH = json.load(open(f'{IN}/channels.json'))
BINS = np.arange(1, 46); BANDS = N1['bands']; FS = 250
print('N1 id', N1_ID, '| N0 id', N0_ID)


# ================= 2. Features per segment (cached) =================
# Log power in 1-Hz bins per channel, for the original reference (model input) and CAR. Segments flagged flat in step-1 are dropped.
def seg_logpow(X):
    # X (n, C, 1000) uV at 250 Hz -> (n, C, 44) log10 power in bins [1,2), ..., [44,45)
    f, P = scipy.signal.welch(X.astype(np.float64), FS, nperseg=500, axis=-1)
    out = np.stack([P[..., (f >= a) & (f < a + 1)].mean(-1) for a in BINS[:-1]], -1)
    return np.log10(out + 1e-12).astype(np.float32)

def cohort(ds):
    df = pd.read_csv(f'{IN}/tables/cohort_{ds}.csv', dtype={'sid': str})
    return df[df.included].reset_index(drop=True)

def features(ds, c):
    fn = f'{OUT}/feat/{ds}_{c}.npz'
    if os.path.exists(fn) and str(np.load(fn)['n1_id']) == N1_ID:
        return dict(np.load(fn, allow_pickle=True))
    coh = cohort(ds); F = {'orig': [], 'car': []}; subj, segidx, p2p = [], [], []
    for i, sid in enumerate(coh.sid):
        z = np.load(f'{IN}/seg/{ds}/{c}/{sid}.npz'); X = z['X'][~z['flat']]
        F['orig'].append(seg_logpow(X)); F['car'].append(seg_logpow(X - X.mean(1, keepdims=True)))
        subj.append(np.full(len(X), i)); segidx.append(np.arange(len(X))); p2p.append(z['p2p'][~z['flat']])
        names = [str(n) for n in z['ch_names']]
    d = {'orig': np.concatenate(F['orig']), 'car': np.concatenate(F['car']), 'subj': np.concatenate(subj), 'segidx': np.concatenate(segidx),
         'p2p': np.concatenate(p2p), 'sids': coh.sid.values.astype(str), 'labels': coh.label.values.astype(int), 'ch_names': np.array(names), 'n1_id': N1_ID}
    np.savez(fn, **d)
    return d

t0 = time.time(); FEAT = {}
for ds in DATASETS:
    for c in CONDS[ds]:
        ts = time.time(); FEAT[ds, c] = features(ds, c)
        print(f'{ds} {c}: {len(FEAT[ds, c]["sids"])} subjects, {len(FEAT[ds, c]["subj"])} segments, {len(FEAT[ds, c]["ch_names"])} channels  ({time.time() - ts:.0f} s)')
        if (ds, c) == ('HUSM', 'EC') and time.time() - ts > 1:   # rough projection from segment x channel counts of the step-1 cohort tables
            work = lambda d_, c_: (lambda t: t[f'n_seg_{c_}'].sum())(cohort(d_)) * {'HUSM': 19, 'MODMA': 128, 'PREDCT': 60}[d_]
            tot = sum(work(d_, c_) for d_ in DATASETS for c_ in CONDS[d_])
            print(f'   projected feature time ~{(time.time() - ts) * tot / work("HUSM", "EC") / 60:.0f} min; statistics afterwards ~5-10 min')
print(f'features done in {(time.time() - t0) / 60:.1f} min')


# ================= 3. Helpers (statistics, channel lookup) =================
RNG = np.random.default_rng(2026)

def band_mean(F, band):   # F (..., 44) -> mean over the bins of a band
    a, b = BANDS[band]; return F[..., a - 1:b - 1].mean(-1)

def subj_mean(F, subj, n):
    return np.stack([F[subj == i].mean(0) for i in range(n)])

def boot_auc(y, s, n=N_BOOT):
    ok = np.isfinite(s); y, s = y[ok], s[ok]
    if len(np.unique(y)) < 2 or np.unique(s).size < 2:
        return np.nan, np.nan, np.nan
    auc = roc_auc_score(y, s); bs = []
    for _ in range(n):
        i = RNG.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2: bs.append(roc_auc_score(y[i], s[i]))
    return auc, *np.percentile(bs, [2.5, 97.5])

def bh(p):
    p = np.asarray(p, float); q = np.full_like(p, np.nan); ok = np.isfinite(p)
    if ok.any():
        r = scipy.stats.false_discovery_control(p[ok]); q[ok] = r
    return q

def find_ch(ds, names, common):
    # dataset channel index of a common 10-20 name (via channels.json), or None
    m = dict(zip(CH['common'], CH['map'][ds])); want = m.get(common, common).upper(); up = [n.upper() for n in names]
    return up.index(want) if want in up else None

def save_fig(fig, name):
    fig.savefig(f'{OUT}/figures/{name}.pdf', bbox_inches='tight'); plt.close(fig)


# ================= 4. A — Subject-level structure =================
# ICC(1) per channel × band on segment log power; Kish design effect and effective sample size; subject identification (first half of a subject's segments enrolled, second half probed).
def icc1(Y, g):
    # Y (n_seg, k features), g subject index -> ICC(1) per feature (one-way ANOVA estimator, unequal group sizes)
    ids = np.unique(g); n = np.array([(g == i).sum() for i in ids]); N, a = len(g), len(ids)
    gm = Y.mean(0); mu = np.stack([Y[g == i].mean(0) for i in ids])
    msb = (n[:, None] * (mu - gm) ** 2).sum(0) / (a - 1)
    msw = sum(((Y[g == i] - mu[k]) ** 2).sum(0) for k, i in enumerate(ids)) / (N - a)
    n0 = (N - (n ** 2).sum() / N) / (a - 1)
    return (msb - msw) / (msb + (n0 - 1) * msw), n.mean()

def identify(F, subj, n):
    # enrol = first half, probe = second half of each subject's segments (time order)
    Z = F.reshape(len(F), -1); E, P = [], []
    for i in range(n):
        idx = np.where(subj == i)[0]; h = len(idx) // 2
        E.append(Z[idx[:h]].mean(0)); P.append(Z[idx[h:]].mean(0))
    E, P = np.array(E), np.array(P); mu, sd = E.mean(0), E.std(0) + 1e-9
    E, P = (E - mu) / sd, (P - mu) / sd
    R = np.corrcoef(P, E)[:n, n:]
    return float((R.argmax(1) == np.arange(n)).mean())

rows = []
for (ds, c), d in FEAT.items():
    n = len(d['sids']); F = d['orig']
    for b in BANDS:
        icc, mbar = icc1(band_mean(F, b), d['subj'])
        deff = 1 + (mbar - 1) * np.median(icc)
        rows.append({'dataset': ds, 'condition': c, 'band': b, 'n_subjects': n, 'mean_segments': round(mbar, 1),
                     'icc_median': round(float(np.median(icc)), 3), 'icc_q25': round(float(np.percentile(icc, 25)), 3), 'icc_q75': round(float(np.percentile(icc, 75)), 3),
                     'n_eff_segments': round(n * mbar / deff, 1), 'n_eff_over_subjects': round(mbar / deff, 2),
                     'ident_acc': round(identify(band_mean(F, b)[..., None], d['subj'], n), 3)})
    rows.append({'dataset': ds, 'condition': c, 'band': 'all 1-45 Hz', 'n_subjects': n, 'ident_acc': round(identify(F, d['subj'], n), 3),
                 'chance': round(1 / n, 3)})
A = pd.DataFrame(rows); A.insert(0, 'n1_id', N1_ID); A.to_csv(f'{OUT}/tables/A_subject_structure.csv', index=False)
print(A.drop(columns='n1_id').to_string(index=False))


# ================= 5. B — Group-difference profile over channels and frequency =================
# Cohen's d of subject-mean log power, label 1 minus label 0. FDR over all channel × bin cells within dataset × condition × reference. The figure shows, per 1-Hz bin, the largest |d| over channels and the number of FDR-significant channels.
rowsB, cells = [], []
for (ds, c), d in FEAT.items():
    y = d['labels']; n = len(y)
    for ref in ['orig', 'car']:
        S = subj_mean(d[ref], d['subj'], n)                       # (n, C, 44)
        a, b = S[y == 1], S[y == 0]
        sp = np.sqrt(((len(a) - 1) * a.var(0, ddof=1) + (len(b) - 1) * b.var(0, ddof=1)) / (len(a) + len(b) - 2))
        dd = (a.mean(0) - b.mean(0)) / (sp + 1e-12)
        p = scipy.stats.ttest_ind(a, b, axis=0, equal_var=False).pvalue
        q = bh(p.ravel()).reshape(p.shape)
        np.savez(f'{OUT}/tables/B_effects_{ds}_{c}_{ref}.npz', d=dd, p=p, q=q, ch_names=d['ch_names'], bins=BINS[:-1], n1_id=N1_ID)
        for k, lo in enumerate(BINS[:-1]):
            j = np.argmax(np.abs(dd[:, k]))
            cells.append({'dataset': ds, 'condition': c, 'ref': ref, 'bin_hz': f'{lo}-{lo + 1}', 'max_abs_d': round(float(abs(dd[j, k])), 3),
                          'd_at_max': round(float(dd[j, k]), 3), 'channel_at_max': d['ch_names'][j], 'n_channels_fdr': int((q[:, k] < 0.05).sum()), 'n_channels': len(dd)})
        for band, (lo, hi) in BANDS.items():
            sl = slice(lo - 1, hi - 1)
            rowsB.append({'dataset': ds, 'condition': c, 'ref': ref, 'band': band, 'n_cells': dd[:, sl].size,
                          'n_cells_fdr': int((q[:, sl] < 0.05).sum()), 'median_abs_d': round(float(np.median(np.abs(dd[:, sl]))), 3),
                          'max_abs_d': round(float(np.abs(dd[:, sl]).max()), 3), 'share_positive_d': round(float((dd[:, sl] > 0).mean()), 3)})
B = pd.DataFrame(rowsB); B.insert(0, 'n1_id', N1_ID); B.to_csv(f'{OUT}/tables/B_band_summary.csv', index=False)
Bc = pd.DataFrame(cells); Bc.insert(0, 'n1_id', N1_ID); Bc.to_csv(f'{OUT}/tables/B_profile_by_bin.csv', index=False)
print(B.drop(columns='n1_id').to_string(index=False))

keys = list(FEAT)
fig, ax = plt.subplots(2, len(keys), figsize=(3.2 * len(keys), 5), sharex=True)
for k, (ds, c) in enumerate(keys):
    for ref, ls in [('orig', '-'), ('car', '--')]:
        s = Bc[(Bc.dataset == ds) & (Bc.condition == c) & (Bc.ref == ref)]
        ax[0, k].plot(BINS[:-1] + 0.5, s.max_abs_d, ls, color='k', lw=1, label=ref)
        ax[1, k].plot(BINS[:-1] + 0.5, s.n_channels_fdr / s.n_channels, ls, color='k', lw=1)
    ax[0, k].set_title(f'{ds} {c}', fontsize=9); ax[1, k].set_xlabel('Hz')
ax[0, 0].set_ylabel('max |d| over channels'); ax[1, 0].set_ylabel('share of channels FDR<0.05'); ax[0, 0].legend(fontsize=7)
save_fig(fig, 'B_effect_profile')


# ================= 6. C — Candidate non-brain sources and their association with the label =================
# All variables are per subject. Clinical scores that define or overlap the label (BDI, PHQ-9) are not tested; STAI is reported but marked clinical.
def proxies(ds, c, d):
    # EMG proxy: mean log power 30-45 Hz at edge channels; EOG proxy: mean log power 1-4 Hz at Fp1/Fp2 (original reference)
    n = len(d['sids']); S = subj_mean(d['orig'], d['subj'], n); names = list(d['ch_names'])
    edge = [i for i in (find_ch(ds, names, x) for x in ['Fp1', 'Fp2', 'F7', 'F8', 'T7', 'T8']) if i is not None]
    fp = [i for i in (find_ch(ds, names, x) for x in ['Fp1', 'Fp2']) if i is not None]
    return {'emg_proxy_logpow_30_45_edge': S[:, edge, 29:44].mean((1, 2)), 'eog_proxy_logpow_1_4_fp': S[:, fp, 0:3].mean((1, 2))}

VARS = {}   # (ds, c) -> DataFrame of subject variables (non-brain), aligned with FEAT order
rowsC = []
for (ds, c), d in FEAT.items():
    coh = cohort(ds).set_index('sid').loc[d['sids']].reset_index(); y = d['labels']; n = len(y)
    v = pd.DataFrame({'sid': d['sids']})
    v['n_segments'] = coh[f'n_seg_{c}'].values
    v['share_seg_p2p_gt500'] = (coh[f'n_p2p_gt500_{c}'] / coh[f'n_seg_{c}']).values
    v['median_seg_p2p'] = [np.median(d['p2p'][d['subj'] == i]) for i in range(n)]
    v['n_bad_channels'] = coh[f'n_bad_ch_{c}'].values
    v['line_noise_ratio_log'] = np.log10(coh[f'line_ratio_med_{c}'].values.astype(float) + 1e-12)   # line +-1 Hz over 1-45 Hz (raw); denominator holds EEG power
    if ds != 'MODMA': v['n_stored_signals'] = coh[f'n_signals_{c}'].values
    for k, val in proxies(ds, c, d).items(): v[k] = val
    if 'alpha_occ_EC_over_EO' in coh: v['alpha_reactivity_log'] = np.log10(coh['alpha_occ_EC_over_EO'].values)
    if 'age' in coh: v['age'] = pd.to_numeric(coh['age'], errors='coerce').values
    if 'sex' in coh: v['sex'] = coh['sex'].astype(str).values
    if 'education_y' in coh: v['education_y'] = coh['education_y'].values
    if 'stai' in coh: v['stai_clinical'] = coh['stai'].values
    per = coh[f'period_{c}'].astype(str).values
    VARS[ds, c] = v
    for col in v.columns[1:]:
        x = v[col]
        if col == 'sex':
            levels = sorted(set(x)); xb = (x == levels[0]).astype(float).values
            tab = pd.crosstab(x, y); p = scipy.stats.fisher_exact(tab.values)[1] if tab.shape == (2, 2) else np.nan
            auc, lo, hi = boot_auc(y, xb); kind = f'binary ({levels[0]}=1)'
        else:
            xv = pd.to_numeric(x, errors='coerce').values.astype(float); ok = np.isfinite(xv)
            p = scipy.stats.mannwhitneyu(xv[ok & (y == 1)], xv[ok & (y == 0)]).pvalue if np.unique(xv[ok]).size > 1 else np.nan
            auc, lo, hi = boot_auc(y, xv); kind = 'numeric'
        rowsC.append({'dataset': ds, 'condition': c, 'variable': col, 'kind': kind, 'n': int(pd.notna(x).sum()),
                      'mean_label1': np.nan if col == 'sex' else round(float(np.nanmean(pd.to_numeric(x[y == 1], errors='coerce'))), 4),
                      'mean_label0': np.nan if col == 'sex' else round(float(np.nanmean(pd.to_numeric(x[y == 0], errors='coerce'))), 4),
                      'auroc': round(auc, 3), 'ci_lo': round(lo, 3), 'ci_hi': round(hi, 3), 'p': p})
    if len(set(per)) > 1:   # recording period: categorical
        tab = pd.crosstab(per, y); chi = scipy.stats.chi2_contingency(tab.values)
        cv = np.sqrt(chi[0] / (tab.values.sum() * (min(tab.shape) - 1)))
        rowsC.append({'dataset': ds, 'condition': c, 'variable': 'recording_period', 'kind': f'categorical, Cramer V {cv:.2f}',
                      'n': n, 'auroc': np.nan, 'p': chi[1], 'mean_label1': np.nan, 'mean_label0': np.nan,
                      'crosstab': '; '.join(f'{r}: label0 {tab.loc[r].get(0, 0)}, label1 {tab.loc[r].get(1, 0)}' for r in tab.index)})
C = pd.DataFrame(rowsC)
C['q_fdr'] = C.groupby(['dataset', 'condition'])['p'].transform(lambda s: pd.Series(bh(s.values), index=s.index))
C.insert(0, 'n1_id', N1_ID); C.to_csv(f'{OUT}/tables/C_nonbrain_association.csv', index=False)
show = C.drop(columns=['n1_id']).copy(); show['p'] = show['p'].map(lambda x: f'{x:.2g}' if pd.notna(x) else ''); show['q_fdr'] = show['q_fdr'].map(lambda x: f'{x:.2g}' if pd.notna(x) else '')
print(show.to_string(index=False))


# ================= 7. D — Negative-control classifiers on the step-1 folds =================
# Same folds as every later model (train + validation subjects for fitting). Feature sets: acquisition (segments, stored signals, bad channels), artefact (share of segments > 500 µV), demographics (age, sex, education where documented), all non-brain together; separately the mixed proxies (line-noise ratio, median p2p, EMG/EOG proxies), which also contain brain signal; and EEG band power (subject-mean log power, 5 bands × channels, original reference) as comparator.
# negative-control sets hold no EEG power: line-noise ratio, median p2p and the EMG/EOG proxies contain brain signal, so they form a separate 'mixed' set
SETS = {'acquisition': ['n_segments', 'n_stored_signals', 'n_bad_channels'],
        'artefact': ['share_seg_p2p_gt500'],
        'demographics': ['age', 'sex', 'education_y']}
SETS['all_nonbrain'] = sum(SETS.values(), [])
SETS['mixed_proxies'] = ['line_noise_ratio_log', 'median_seg_p2p', 'emg_proxy_logpow_30_45_edge', 'eog_proxy_logpow_1_4_fp']

def matrix(v, cols):
    M = []
    for col in cols:
        if col not in v: continue
        if col == 'sex': M.append((v[col] == sorted(set(v[col]))[0]).astype(float).values)
        else: M.append(pd.to_numeric(v[col], errors='coerce').values.astype(float))
    if not M: return None
    M = np.column_stack(M); M = np.where(np.isfinite(M), M, np.nanmedian(M, 0))   # missing -> median (age missing in a few subjects)
    keep = M.std(0) > 0
    return M[:, keep] if keep.any() else None

def cv_scores(M, y, meta):
    s = np.full(len(y), np.nan)
    for f in range(10):
        tr = np.concatenate([meta[f'k10_f{f}_train'], meta[f'k10_f{f}_val']]); te = meta[f'k10_f{f}_test']
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(M[tr], y[tr])
        s[te] = clf.predict_proba(M[te])[:, 1]
    return s

rowsD = []
for (ds, c), d in FEAT.items():
    meta = np.load(f'{IN}/meta__{ds}.npz', allow_pickle=True)
    assert list(meta['sids'].astype(str)) == list(d['sids']), f'{ds}: subject order differs from the step-1 folds'
    y = d['labels']; v = VARS[ds, c]; n = len(y)
    eeg = np.concatenate([band_mean(subj_mean(d['orig'], d['subj'], n), b) for b in BANDS], 1)
    sets = {k: matrix(v, cols) for k, cols in SETS.items()}; sets['eeg_band_power'] = eeg
    for name, M in sets.items():
        if M is None: continue
        s = cv_scores(M, y, meta); auc, lo, hi = boot_auc(y, s)
        null = [roc_auc_score(yp, cv_scores(M, yp, meta)) for yp in (RNG.permutation(y) for _ in range(N_PERM))]
        rowsD.append({'dataset': ds, 'condition': c, 'feature_set': name, 'n_features': M.shape[1], 'auroc': round(auc, 3), 'ci_lo': round(lo, 3), 'ci_hi': round(hi, 3),
                      'acc': round(float(((s >= .5) == y).mean()), 3), 'bal_acc': round(balanced_accuracy_score(y, s >= .5), 3),
                      'perm_p': round((1 + sum(a >= auc for a in null)) / (1 + N_PERM), 4)})
    pd.DataFrame({'sid': d['sids'], 'label': y}).to_csv(f'{OUT}/tables/D_subjects_{ds}_{c}.csv', index=False)
D = pd.DataFrame(rowsD); D.insert(0, 'n1_id', N1_ID); D.to_csv(f'{OUT}/tables/D_negative_control.csv', index=False)
print(D.drop(columns='n1_id').to_string(index=False))


# ================= 8. E — Signal identity check for pairs flagged in step-1 =================
# A pair is called identical only if, at the best lag, the largest absolute sample difference over all channels is below 1e-3 µV. Otherwise both subjects stay in the cohort as separate subjects.
dup_file = f'{IN}/tables/duplicates.csv'
pairs = pd.read_csv(dup_file, dtype={'sid_a': str, 'sid_b': str}) if os.path.exists(dup_file) else pd.DataFrame()
rowsE = []
for _, r in pairs.iterrows():
    ds, c = r['dataset'], r['condition']
    za, zb = np.load(f'{IN}/seg/{ds}/{c}/{r.sid_a}.npz'), np.load(f'{IN}/seg/{ds}/{c}/{r.sid_b}.npz')
    A_ = np.concatenate(list(za['X']), -1).astype(np.float64); B_ = np.concatenate(list(zb['X']), -1).astype(np.float64)   # (C, T)
    a0, b0 = A_[0] - A_[0].mean(), B_[0] - B_[0].mean()
    xc = scipy.signal.correlate(a0, b0, mode='full', method='fft'); lag = int(np.argmax(xc) - (len(b0) - 1))
    rpk = float(xc.max() / (np.linalg.norm(a0) * np.linalg.norm(b0) + 1e-12))
    if lag >= 0: Aa, Bb = A_[:, lag:], B_
    else: Aa, Bb = A_, B_[:, -lag:]
    L = min(Aa.shape[1], Bb.shape[1]); diff = float(np.abs(Aa[:, :L] - Bb[:, :L]).max()) if L else np.nan
    rowsE.append({'dataset': ds, 'condition': c, 'sid_a': r.sid_a, 'sid_b': r.sid_b, 'n_samples_a': A_.shape[1], 'n_samples_b': B_.shape[1],
                  'best_lag_samples': lag, 'peak_xcorr_ch0': round(rpk, 6), 'overlap_samples': L, 'max_abs_diff_uV': diff,
                  'identical': bool(diff < 1e-3) if np.isfinite(diff) else False})
E = pd.DataFrame(rowsE, columns=['dataset', 'condition', 'sid_a', 'sid_b', 'n_samples_a', 'n_samples_b', 'best_lag_samples', 'peak_xcorr_ch0',
                                 'overlap_samples', 'max_abs_diff_uV', 'identical'])
E.insert(0, 'n1_id', N1_ID); E.to_csv(f'{OUT}/tables/E_identity_check.csv', index=False)
print(E.drop(columns='n1_id').to_string(index=False) if len(E) else 'no flagged pairs in step 1')


# ================= 8b. F — Recording filter and line noise per subject =================
# Per subject, from the step-1 audit spectrum (native rate, original reference, mean over channels): reference level = median log power 20-30 Hz; roll-off = first frequency above 30 Hz where power stays 20 dB (2 log units) below that level; line present = raw line-noise ratio above 1e-6. From the HUSM EDF files, only the technical filter fields (highpass, lowpass as stored in the header) are read; no other header field is read or printed. Each variable is tested against the label (AUROC with bootstrap CI; Fisher for binary).
def rolloff(f, p):   # p: log10 power (mean over channels); returns roll-off frequency or NaN
    ok = (f >= 20) & (f <= 30); ref = np.median(p[ok]); hi = np.where((f > 30) & (f < f[-1] - 2))[0]
    below = p[hi] < ref - 2.0
    for k in range(len(hi)):
        if below[k:k + 6].all(): return float(f[hi[k]])        # stays below for >= 3 Hz (6 bins of 0.5 Hz)
    return np.nan
rowsF = []
for ds in DATASETS:
    for c in CONDS[ds]:
        coh = cohort(ds)
        for _, r in coh.iterrows():
            z = np.load(f'{IN}/psd/{ds}/{c}/{r.sid}.npz'); f = z['freqs']; p = np.log10(z['psd'][0].mean(0) + 1e-12)
            rowsF.append({'dataset': ds, 'condition': c, 'sid': r.sid, 'label': int(r.label), 'rolloff_hz': rolloff(f, p),
                          'line_ratio': float(np.median(z['line_ratio'])), 'line_present': bool(np.median(z['line_ratio']) > 1e-6),
                          'logpow_35_45': float(p[(f >= 35) & (f <= 45)].mean() - np.median(p[(f >= 20) & (f <= 30)]))})
FD = pd.DataFrame(rowsF)
# technical EDF filter fields for HUSM (only highpass/lowpass, as parsed by MNE; nothing else from the header)
edf = glob.glob(os.path.join(CFG['data']['HUSM'], '**', '*.edf'), recursive=True)
if edf:
    import mne, re
    tech = []
    for p in edf:
        m = re.search(r'sub-(HS|MDDS)(\d+)_task-eyes(Closed|Open)', os.path.basename(p)) or re.search(r'(H|MDD)\s*S(\d+)\s*(EC|EO)', os.path.basename(p))
        if not m: continue
        grp = 'HS' if m.group(1) in ('HS', 'H') else 'MDDS'; cond = 'EC' if m.group(3) in ('Closed', 'EC') else 'EO'
        info = mne.io.read_raw_edf(p, preload=False, verbose='ERROR').info
        tech.append({'sid': f'sub-{grp}{int(m.group(2))}', 'condition': cond, 'edf_highpass': info['highpass'], 'edf_lowpass': info['lowpass'], 'file_kind': 'bids' if 'sub-' in os.path.basename(p) else 'original'})
    T = pd.DataFrame(tech).drop_duplicates(['sid', 'condition', 'file_kind'])
    T.to_csv(f'{OUT}/tables/F_husm_edf_filter_fields.csv', index=False)
    print('HUSM EDF filter fields by group:'); print(T.assign(group=T.sid.str.contains('MDDS').map({True: 'MDD', False: 'HC'})).groupby(['file_kind', 'condition', 'group'])[['edf_highpass', 'edf_lowpass']].agg(lambda s: s.round(2).value_counts().to_dict()).to_string())
else:
    print('no HUSM EDF files found: technical filter fields not read')
rowsT = []
for (ds, c), g in FD.groupby(['dataset', 'condition']):
    y = g.label.values
    for v in ['rolloff_hz', 'logpow_35_45']:
        x = g[v].values.astype(float); auc, lo, hi = boot_auc(y, x)
        rowsT.append({'dataset': ds, 'condition': c, 'variable': v, 'n_defined': int(np.isfinite(x).sum()),
                      'median_label0': round(float(np.nanmedian(x[y == 0])), 2) if np.isfinite(x[y == 0]).any() else np.nan,
                      'median_label1': round(float(np.nanmedian(x[y == 1])), 2) if np.isfinite(x[y == 1]).any() else np.nan, 'auroc': round(auc, 3), 'ci_lo': round(lo, 3), 'ci_hi': round(hi, 3)})
    tab = pd.crosstab(g.line_present, y)
    rowsT.append({'dataset': ds, 'condition': c, 'variable': 'line_present', 'n_defined': len(g),
                  'median_label0': int(g[(y == 0)].line_present.sum()), 'median_label1': int(g[(y == 1)].line_present.sum()),
                  'auroc': round(boot_auc(y, g.line_present.values.astype(float))[0], 3),
                  'fisher_p': scipy.stats.fisher_exact(tab.values)[1] if tab.shape == (2, 2) else np.nan})
FT = pd.DataFrame(rowsT); FT.insert(0, 'n1_id', N1_ID)
FD.to_csv(f'{OUT}/tables/F_filter_line_per_subject.csv', index=False); FT.to_csv(f'{OUT}/tables/F_filter_line_association.csv', index=False)
print('(line_present rows: median_label0/1 = number of subjects WITH line noise per label)'); print(FT.drop(columns='n1_id').to_string(index=False))
fig, axs = plt.subplots(1, len(FEAT), figsize=(2.4 * len(FEAT), 2.6), squeeze=False)
for k, (ds, c) in enumerate(FEAT):
    g = FD[(FD.dataset == ds) & (FD.condition == c)]
    for lab, col in [(0, '#3B6FB6'), (1, '#C8553D')]:
        x = g[g.label == lab].logpow_35_45; axs[0, k].scatter(np.full(len(x), lab) + RNG.uniform(-.12, .12, len(x)), x, s=6, c=col)
    axs[0, k].set_xticks([0, 1]); axs[0, k].set_xticklabels(['low/HC', 'high/MDD'], fontsize=7); axs[0, k].set_title(f'{ds} {c}', fontsize=8, loc='left')
axs[0, 0].set_ylabel('log power 35-45 Hz minus 20-30 Hz')
save_fig(fig, 'F_highfreq_drop')


# ================= 9. Summary and zip =================
lines = [f'Step 2 (dataset analyses) | n1_id {N1_ID} | n0_id {N0_ID}']
for (ds, c) in FEAT:
    a = A[(A.dataset == ds) & (A.condition == c)]; b = B[(B.dataset == ds) & (B.condition == c) & (B.ref == 'orig')]
    dd = D[(D.dataset == ds) & (D.condition == c)].set_index('feature_set')['auroc'].to_dict()
    cs = C[(C.dataset == ds) & (C.condition == c) & (C.q_fdr < 0.05)]['variable'].tolist()
    lines.append(f'{ds} {c}: ident {a[a.band == "all 1-45 Hz"].ident_acc.iloc[0]:.2f} (chance {1 / len(FEAT[ds, c]["sids"]):.3f}); '
                 f'ICC median by band {dict(zip(a.band[:5], a.icc_median[:5]))}; FDR cells by band {dict(zip(b.band, b.n_cells_fdr))}; '
                 f'non-brain variables FDR<0.05 {cs}; negative-control AUROC {dd}')
if len(E): lines.append('identity: ' + '; '.join(f'{r.dataset} {r.condition} {r.sid_a}/{r.sid_b} identical={r.identical} (max diff {r.max_abs_diff_uV:.3g} uV, lag {r.best_lag_samples})' for r in E.itertuples()))
open(f'{OUT}/summary.txt', 'w').write('\n'.join(lines)); print('\n'.join(lines))
