"""Step 5: subject-level statistics, Figures 1-8 and the tables of the article.

Usage:
    python scripts/05_figures_tables.py --config config.yaml

Reads the outputs of steps 1-4 under <output> and writes to <output>/05_figures_tables:
Figure_1-8 (PNG at 400 dpi and PDF), table3_subjectwise_metrics.csv, table4_nonbrain.csv, table5_identical_recordings.csv,
husm_shortcut_checks.csv, crossdataset_metrics.csv, the per-figure values and summary.txt (the numbers quoted in the text).
Subject-level metrics: balanced accuracy and AUROC on the subject probability averaged over seeds, 95 % bootstrap intervals over
subjects (2000 resamples within each class), two-sided permutation test of the subject labels (2000 permutations). CPU, about 20 s.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, 'src'))
from shortcut_eeg.config import STEP_DIRS, load_config, parser, step_dir  # noqa: E402

args = parser(__doc__.splitlines()[0]).parse_args()
CFG = load_config(args.config)
import glob, re
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import spearmanr

INPUT_ROOTS = [CFG['output']]            # outputs of steps 1-4
OUT = step_dir(CFG, 'figures_tables')    # figures, tables and the summary go here
N_BOOT, N_PERM, SEED = 2000, 2000, 2026
MODELS = ['SVM', 'EEGNet', 'EEGConformer', 'GCTNet']   # a model without result files is skipped
NAMES = {'SVM': 'SVM', 'EEGNet': 'EEGNet', 'EEGConformer': 'EEG Conformer', 'GCTNet': 'GCTNet'}
CELLS = [('HUSM', 'EC'), ('HUSM', 'EO'), ('MODMA', 'EC'), ('PREDCT', 'EC'), ('PREDCT', 'EO')]
DSN = {'HUSM': 'HUSM', 'MODMA': 'MODMA', 'PREDCT': 'PRED+CT'}
SHORT = {'HUSM': 'H', 'MODMA': 'M', 'PREDCT': 'P'}
DUPLICATES = {'sub-HS27', 'sub-HS30', 'sub-MDDS33', 'sub-MDDS34'}
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'legend.fontsize': 7, 'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 400,
                     'savefig.bbox': 'tight', 'axes.titlelocation': 'left', 'legend.frameon': False, 'pdf.fonttype': 42})
GC = {0: '#2F5D8A', 1: '#B2443A'}            # control, patient
MC = {'SVM': '#C9A227', 'EEGNet': '#2F5D8A', 'EEGConformer': '#B2443A', 'GCTNet': '#5B8C5A'}
MM = {'SVM': 'D', 'EEGNet': 'o', 'EEGConformer': 's', 'GCTNet': '^'}

def find(pattern, parent=None):
    """All files matching a name pattern under INPUT_ROOTS; parent: required name of the parent folder."""
    out = []
    for r in INPUT_ROOTS:
        out += glob.glob(os.path.join(r, '**', pattern), recursive=True)
    if parent: out = [f for f in out if os.path.basename(os.path.dirname(f)) == parent]
    return sorted(set(out))

def letter(ax, l, dx=-0.15, dy=1.06):
    ax.text(dx, dy, l, transform=ax.transAxes, fontsize=9, fontweight='bold', va='bottom', ha='left')

def save(fig, name):
    fig.savefig(os.path.join(OUT, name))
    fig.savefig(os.path.join(OUT, os.path.splitext(name)[0] + '.pdf'))  # vector copy for the journal
    plt.close(fig); print('saved', name, '+ pdf')

def pick(files):
    best, score = None, -1
    for f in files:
        d = pd.read_csv(f)
        s = d[(d.split == 'subject') & (d.band_removed == 'none')].p.notna().sum() if 'p' in d else len(d)
        if s > score: best, score = f, s
    return best

S, P, SL = {}, {}, {}
for m in MODELS:
    fp = pick(find(f'subject_predictions_{m}.csv', STEP_DIRS['benchmark']))
    if fp is None: print('no results for', m); continue
    P[m] = pd.read_csv(fp); S[m] = pd.read_csv(os.path.join(os.path.dirname(fp), f'summary_{m}.csv'))
    print(m, 'run', S[m].n2_id.iloc[0], '|', fp)
    fl = find(f'summary_{m}.csv', STEP_DIRS['segment_long'])
    if fl: SL[m] = pd.read_csv(fl[0]); print('  long segment-wise run', SL[m].n2_id.iloc[0])
MODELS = [m for m in MODELS if m in P]
MAIN = list(MODELS)
SUPP = []

T = os.path.dirname(find('F_filter_line_per_subject.csv')[-1])
A = pd.read_csv(f'{T}/A_subject_structure.csv'); C = pd.read_csv(f'{T}/C_nonbrain_association.csv')
D = pd.read_csv(f'{T}/D_negative_control.csv'); E = pd.read_csv(f'{T}/E_identity_check.csv')
F = pd.read_csv(f'{T}/F_filter_line_per_subject.csv')
COH = next(d for d in (pd.read_csv(f) for f in find('cohort_HUSM.csv')) if 'n_signals_EC' in d); COH = COH[COH.included]
P3 = pd.read_csv(find('subject_predictions_n3.csv')[0])
print('step-2 tables:', T, '| run', A.n1_id.iloc[0])

rng = np.random.default_rng(SEED)
def avg_p(m, ds, cond, band='none', split='subject'):
    d = P[m]; d = d[(d.split == split) & (d.ds == ds) & (d.cond == cond) & (d.band_removed == band)]
    return d.groupby('sid').agg(p=('p', 'mean'), label=('label', 'first')).reset_index().dropna(subset=['p'])

def auc(y, p):
    r = pd.Series(p).rank().values; n1 = (y == 1).sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

def bacc(y, p): yh = (p >= 0.5).astype(int); return 0.5 * ((yh[y == 1] == 1).mean() + (yh[y == 0] == 0).mean())

def boot(y, p, fn):
    i1, i0 = np.where(y == 1)[0], np.where(y == 0)[0]; v = []
    for _ in range(N_BOOT):
        idx = np.r_[rng.choice(i1, len(i1)), rng.choice(i0, len(i0))]; v.append(fn(y[idx], p[idx]))
    return np.percentile(v, [2.5, 97.5])

def perm_p(y, p):
    a0 = abs(auc(y, p) - 0.5); k = sum(abs(auc(rng.permutation(y), p) - 0.5) >= a0 for _ in range(N_PERM))
    return (k + 1) / (N_PERM + 1)

rows, AVG = [], {}
for m in MODELS:
    for ds, cond in CELLS:
        a = avg_p(m, ds, cond); AVG[(m, ds, cond)] = a; y, p = a.label.values, a.p.values
        s = S[m]; s = s[(s.split == 'subject') & (s.ds == ds) & (s.cond == cond) & (s.band_removed == 'none')].iloc[0]
        bb, ba = boot(y, p, bacc), boot(y, p, auc)
        rows.append(dict(model=m, ds=ds, cond=cond, n=len(a), n_seeds=int(s['count']), acc_mean=100 * s['mean'],
                         acc_sd=100 * s['std'] if s['count'] > 1 else np.nan, bacc=100 * bacc(y, p), bacc_lo=100 * bb[0], bacc_hi=100 * bb[1],
                         auroc=auc(y, p), auroc_lo=ba[0], auroc_hi=ba[1], perm_p=perm_p(y, p)))
M4 = pd.DataFrame(rows).round(3); M4.to_csv(f'{OUT}/table3_subjectwise_metrics.csv', index=False); print(M4.to_string())

def summ(m, split, ds, cond, src=None):
    s = (src or S)[m]; s = s[(s.split == split) & (s.ds == ds) & (s.cond == cond) & (s.band_removed == 'none')]
    return (100 * s['mean'].iloc[0], 100 * s['std'].iloc[0] if s['count'].iloc[0] > 1 else 0) if len(s) else (np.nan, 0)

x = np.arange(len(CELLS))
def fig_protocols(models, name):
  fig, axs = plt.subplots(1, len(models), figsize=(7.2 if len(models) > 1 else 2.8, 2.6), sharey=True, gridspec_kw=dict(wspace=0.06), squeeze=False); axs = axs[0]

  F1 = []
  for k, m in enumerate(models):
      ax = axs[k]; ax.axhline(50, color='#BDBDBD', lw=0.8, zorder=0)
      seg = [summ(m, 'segment', d, c)[0] for d, c in CELLS]; sub = [summ(m, 'subject', d, c) for d, c in CELLS]
      per = [summ(m, 'perm', d, c)[0] for d, c in CELLS]
      lng = [summ(m, 'segment', d, c, SL)[0] if m in SL else np.nan for d, c in CELLS]
      ax.scatter(x - 0.18, seg, marker='s', s=20, color='#B2443A', label='Segment-wise split', zorder=3)
      ok = ~np.isnan(lng)
      if ok.any():
          ax.scatter((x - 0.18)[ok], np.array(lng)[ok], marker='s', s=20, facecolor='white', edgecolor='#B2443A', lw=1, label='Segment-wise, 300 epochs', zorder=3)
          ax.vlines((x - 0.18)[ok], np.array(seg)[ok], np.array(lng)[ok], color='#B2443A', lw=0.6)
      ax.errorbar(x, [v[0] for v in sub], yerr=[v[1] for v in sub], fmt='o', ms=4, color='#2F5D8A', elinewidth=0.8, label='Subject-wise split', zorder=3)
      ax.scatter(x + 0.18, per, marker='^', s=20, facecolor='white', edgecolor='#8C8C8C', lw=1, label='Subject-wise, labels permuted', zorder=3)
      ax.set_xticks(x); ax.set_xticklabels([f'{SHORT[d]}-{c}' for d, c in CELLS], rotation=45, ha='right'); ax.set_title(NAMES[m], loc='center'); ax.set_ylim(30, 104)
      letter(ax, 'abcd'[k], dx=-0.25 if k == 0 else -0.08)
      for (d, c), a, b, cc, e in zip(CELLS, seg, sub, per, lng): F1.append(dict(model=m, ds=d, cond=c, segment=a, segment_300ep=e, subject=b[0], subject_sd=b[1], permuted=cc))
  axs[0].set_ylabel('Subject accuracy (%)')
  h, l = [], []
  for ax in axs:
      for hh, ll in zip(*ax.get_legend_handles_labels()):
          if ll not in l: h.append(hh); l.append(ll)
  order = ['Subject-wise split', 'Subject-wise, labels permuted', 'Segment-wise split', 'Segment-wise, 300 epochs']
  hl = sorted(zip(h, l), key=lambda z: order.index(z[1])); h, l = [z[0] for z in hl], [z[1] for z in hl]
  fig.legend(h, l, loc='lower center', ncol=4, bbox_to_anchor=(0.5, -0.12))
  save(fig, name); return F1
F1 = fig_protocols(MAIN, 'Figure_1.png') + (fig_protocols(SUPP, 'Figure_A1_GCTNet.png') if SUPP else [])
pd.DataFrame(F1).round(1).to_csv(f'{OUT}/figure1_values.csv', index=False)

bands = ['delta', 'theta', 'alpha', 'beta', 'gamma']; bl = ['δ', 'θ', 'α', 'β', 'γ']
bcol = ['#2F5D8A', '#6D9BC3', '#B2443A', '#C9A227', '#7A5195']; key = [f'{SHORT[d]}-{c}' for d, c in CELLS]
def aval(d, c, b, col): return A[(A.dataset == d) & (A.condition == c) & (A.band == b)][col].iloc[0]
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5), gridspec_kw=dict(width_ratios=[0.85, 1.2, 1.2], wspace=0.5))
ax = axs[0]; ia = [100 * aval(d, c, 'all 1-45 Hz', 'ident_acc') for d, c in CELLS]; ch = [100 * aval(d, c, 'all 1-45 Hz', 'chance') for d, c in CELLS]
ax.bar(x, ia, color='#2F5D8A', width=0.6); ax.scatter(x, ch, marker='_', s=80, color='#B2443A', zorder=3)
for xi, v in zip(x, ia): ax.text(xi, v + 1.5, f'{v:.0f}', ha='center', fontsize=7)
ax.set_xticks(x); ax.set_xticklabels(key, rotation=45, ha='right'); ax.set_ylim(0, 112); ax.set_ylabel('Subject identification (%)'); ax.set_title('Identification')
for j, (col, yl, t) in enumerate([('icc_median', 'ICC of band power', 'Subject share of variance'), ('n_eff_over_subjects', 'Effective obs. per subject', 'Information per subject')]):
    ax = axs[j + 1]
    for b in range(5):
        ax.scatter(x + (b - 2) * 0.13, [aval(d, c, bands[b], col) for d, c in CELLS], s=14, color=bcol[b], marker='osD^v'[b], label=bl[b], zorder=3)
        if col == 'icc_median':
            ax.vlines(x + (b - 2) * 0.13, [aval(d, c, bands[b], 'icc_q25') for d, c in CELLS], [aval(d, c, bands[b], 'icc_q75') for d, c in CELLS], color=bcol[b], lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(key, rotation=45, ha='right'); ax.set_ylabel(yl); ax.set_title(t)
axs[1].set_ylim(0, 1); axs[2].set_ylim(0, 3.2); axs[2].legend(loc='center left', bbox_to_anchor=(1, 0.5), title='Band', title_fontsize=7)
for k, ax in enumerate(axs): letter(ax, 'abc'[k], dx=-0.32 if k == 0 else -0.25)
save(fig, 'Figure_2.png')

fig, axs = plt.subplots(1, 5, figsize=(7.2, 2.9), gridspec_kw=dict(wspace=0.45))
EFF = {}
for k, (d, c) in enumerate(CELLS):
    z = np.load(find(f'B_effects_{d}_{c}_orig.npz')[0], allow_pickle=False); dd, q = z['d'], z['q']
    nf = int((q < 0.05).sum()); EFF[(d, c)] = (nf, dd.size, float(dd.flat[np.abs(dd).argmax()]))
    ax = axs[k]; im = ax.imshow(dd, aspect='auto', cmap='RdBu_r', vmin=-3, vmax=3, extent=[1, 45, dd.shape[0] - 0.5, -0.5], interpolation='nearest')
    yy, xx = np.where(q < 0.05)
    if dd.shape[0] <= 30: ax.scatter(xx + 1.5, yy, s=0.6, color='k', lw=0)
    ax.set_title(f'{DSN[d]} {c}\nFDR {nf}/{dd.size}', fontsize=7); ax.set_xlabel('Hz'); ax.set_xticks([1, 15, 30, 45])
    if dd.shape[0] <= 30: ax.set_yticks(range(dd.shape[0])); ax.set_yticklabels([str(s) for s in z['ch_names']], fontsize=5)
    else: ax.set_yticks([]); ax.set_ylabel(f'{dd.shape[0]} channels', fontsize=7)
cb = fig.colorbar(im, ax=axs, fraction=0.02, pad=0.02); cb.set_label("Cohen's d (patients − controls)")
save(fig, 'Figure_3.png'); print(EFF)

def period_counts(ds):
    s = C[(C.dataset == ds) & (C.variable == 'recording_period')].crosstab.iloc[0]
    out = []
    for part in s.split(';'):
        lab, rest = part.split(':'); n0 = int(re.search(r'label0 (\d+)', rest).group(1)); n1 = int(re.search(r'label1 (\d+)', rest).group(1))
        out.append((f'{DSN[ds]} {lab.strip().replace(".0", "")}', n0, n1))
    return out
per = period_counts('HUSM') + period_counts('MODMA')
rng2 = np.random.default_rng(1)
fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.0), gridspec_kw=dict(hspace=0.55, wspace=0.45)); axs = axs.ravel()
def strip(ax, groups):
    for i, g in enumerate(groups):
        for lbl, off, mk in [(0, -0.17, 'o'), (1, 0.17, 's')]:
            v = g[g.label == lbl].dropna().iloc[:, -1]
            ax.scatter(i + off + rng2.uniform(-.06, .06, len(v)), v, s=6, color=GC[lbl], marker=mk, alpha=0.7)
            ax.hlines(np.median(v), i + off - 0.13, i + off + 0.13, color='k', lw=1.2)
ax = axs[0]; strip(ax, [F[(F.dataset == 'HUSM') & (F.condition == c)][['label', 'rolloff_hz']] for c in ['EC', 'EO']])
ax.set_xticks([0, 1]); ax.set_xticklabels(['HUSM EC', 'HUSM EO']); ax.set_ylabel('Roll-off frequency (Hz)'); ax.set_title('Effective low-pass')
ax = axs[1]; strip(ax, [F[(F.dataset == d) & (F.condition == c)][['label', 'logpow_35_45']] for d, c in CELLS])
ax.set_xticks(range(5)); ax.set_xticklabels(key); ax.set_ylabel('35–45 vs 20–30 Hz (log)'); ax.set_title('High-frequency drop')
ax = axs[2]; tab = pd.crosstab(COH.label, COH.n_signals_EC)
for j, ns in enumerate(sorted(tab.columns)):
    ax.bar(np.array([0, 1]) + (j - 0.5) * 0.35, tab[ns].values, width=0.35, color=['#9E9E9E', '#424242'][j % 2], label=f'{int(ns)} signals')
ax.set_xticks([0, 1]); ax.set_xticklabels(['HC', 'MDD']); ax.set_ylabel('Subjects'); ax.set_title('HUSM stored signals (EC files)'); ax.set_ylim(0, 42); ax.legend(loc='upper left')
ax = axs[3]; yy = np.arange(len(per))[::-1]
ax.barh(yy + 0.18, [p[1] for p in per], height=0.34, color=GC[0], label='HC'); ax.barh(yy - 0.18, [p[2] for p in per], height=0.34, color=GC[1], hatch='///', edgecolor='white', label='MDD')
ax.set_yticks(yy); ax.set_yticklabels([p[0] for p in per]); ax.set_xlabel('Subjects'); ax.set_title('Recording period'); ax.legend(loc='lower right')
for k, ax in enumerate(axs): letter(ax, 'abcd'[k], dx=-0.18 if k < 3 else -0.4)
fig.legend([Line2D([], [], marker='o', ls='', color=GC[0], ms=4), Line2D([], [], marker='s', ls='', color=GC[1], ms=4), Line2D([], [], color='k', lw=1.2)],
           ['HC / low BDI', 'MDD / high BDI', 'Group median'], loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.03))
save(fig, 'Figure_4.png')
summ_F = F.groupby(['dataset', 'condition', 'label'])[['rolloff_hz', 'logpow_35_45']].median().round(2); print(summ_F); print(tab); print(per)

fs_lab = {'acquisition': 'Acquisition', 'artefact': 'Artefact load', 'demographics': 'Demographics', 'mixed_proxies': 'EMG/EOG/line proxies', 'all_nonbrain': 'All non-brain', 'eeg_band_power': 'EEG band power'}
order = list(fs_lab)
fig, axs = plt.subplots(1, 5, figsize=(7.2, 2.5), sharey=True, gridspec_kw=dict(wspace=0.08))
for k, (d, c) in enumerate(CELLS):
    ax = axs[k]; g = D[(D.dataset == d) & (D.condition == c)].set_index('feature_set'); ax.axvline(0.5, color='#BDBDBD', lw=0.8, zorder=0)
    for i, fs in enumerate(order):
        if fs not in g.index: ax.text(0.5, i, 'n.a.', ha='center', va='center', fontsize=7, color='#6B6B6B'); continue
        r = g.loc[fs]; col = '#2F5D8A' if fs == 'eeg_band_power' else '#B2443A'; sig = r.ci_lo > 0.5 or r.ci_hi < 0.5
        ax.plot([r.ci_lo, r.ci_hi], [i, i], color=col, lw=1.2)
        ax.scatter(r.auroc, i, s=20, marker='o' if fs == 'eeg_band_power' else 'D', facecolor=col if sig else 'white', edgecolor=col, zorder=3)
    ax.set_xlim(0.1, 1.02); ax.set_xticks([0.25, 0.5, 0.75, 1.0]); ax.set_xticklabels(['.25', '.5', '.75', '1']); ax.set_title(f'{DSN[d]} {c}'); ax.set_ylim(-0.6, 5.6)
    if k: ax.tick_params(axis='y', length=0)
axs[0].set_yticks(range(6)); axs[0].set_yticklabels([fs_lab[f] for f in order]); axs[0].invert_yaxis()
fig.supxlabel('Cross-validated AUROC for the diagnostic label', y=-0.04, fontsize=8)
save(fig, 'Figure_5.png')

O = []
for m in MODELS:
    s = S[m]; s = s[s.split == 'subject']
    for _, r in s.iterrows(): O.append(dict(model=m, ds=r.ds, cond=r.cond, band=r.band_removed, acc=100 * r['mean']))
O = pd.DataFrame(O).pivot_table(index=['model', 'ds', 'cond'], columns='band', values='acc')[['none'] + bands].round(1)
O.to_csv(f'{OUT}/band_occlusion.csv'); print(O.to_string())
R = []
for m in MODELS:
    for c in ['EC', 'EO']:
        a = AVG[(m, 'HUSM', c)].merge(F[(F.dataset == 'HUSM') & (F.condition == c)][['sid', 'rolloff_hz', 'logpow_35_45']], on='sid')
        for var in ['rolloff_hz', 'logpow_35_45']:
            for g, q in [('all', a), ('HC', a[a.label == 0]), ('MDD', a[a.label == 1])]:
                q = q.dropna(subset=[var]); r, pv = spearmanr(q.p, q[var]); R.append(dict(model=m, cond=c, var=var, group=g, n=len(q), rho=round(r, 3), p=round(pv, 4)))
R = pd.DataFrame(R); R.to_csv(f'{OUT}/score_vs_bandwidth_husm.csv', index=False); print(R.to_string())

occ = [('HUSM', 'EC'), ('HUSM', 'EO'), ('PREDCT', 'EO')]; nm = len(MAIN)
fig = plt.figure(figsize=(7.2, 4.9)); gs = fig.add_gridspec(2, 12, hspace=0.85, wspace=1.4)
top = [fig.add_subplot(gs[0, 4 * k:4 * k + 4]) for k in range(3)]; w = 12 // nm
bot = [fig.add_subplot(gs[1, w * k:w * k + w]) for k in range(nm)]
bl6 = ['δ\n0.5–4', 'θ\n4–8', 'α\n8–13', 'β\n13–30', 'γ\n30–45']
for k, (d, c) in enumerate(occ):
    ax = top[k]; ax.axhline(0, color='#BDBDBD', lw=0.8)
    for j, m in enumerate(MAIN):
        r = O.loc[(m, d, c)]; ax.plot(np.arange(5) + (j - (len(MAIN) - 1) / 2) * 0.1, [r[b] - r['none'] for b in bands], marker=MM[m], lw=0.8, ms=3.5, color=MC[m], label=NAMES[m])
    ax.set_xticks(range(5)); ax.set_xticklabels(bl6); ax.set_title(f'{DSN[d]} {c}, band removed'); ax.set_ylim(-50, 10)
top[0].set_ylabel('Δ accuracy (points)'); top[2].legend(loc='lower left')
for k, m in enumerate(MAIN):
    ax = bot[k]; a = AVG[(m, 'HUSM', 'EC')].merge(F[(F.dataset == 'HUSM') & (F.condition == 'EC')][['sid', 'logpow_35_45']], on='sid')
    for lbl, mk in [(0, 'o'), (1, 's')]:
        q = a[a.label == lbl]; ax.scatter(q.logpow_35_45, q.p, s=8, marker=mk, color=GC[lbl], alpha=0.8)
    rr = R[(R.model == m) & (R.cond == 'EC') & (R['var'] == 'logpow_35_45')].set_index('group')
    ax.set_title(f"{NAMES[m]}\nρ HC {rr.loc['HC', 'rho']:.2f}, MDD {rr.loc['MDD', 'rho']:.2f}".replace('-', '−'), fontsize=7); ax.set_ylim(-0.04, 1.04); ax.set_xlabel('35–45 vs 20–30 Hz (log)', fontsize=7)
    if k == 0: ax.set_ylabel('Subject MDD probability\n(HUSM EC)')
    else: ax.set_yticklabels([])
for a, l in zip(top + bot, 'abcdefg'): letter(a, l, dx=-0.3 if a in (top[0], bot[0]) else -0.12, dy=1.12 if a in top else 1.28)
fig.legend([Line2D([], [], marker='o', ls='', color=GC[0], ms=4), Line2D([], [], marker='s', ls='', color=GC[1], ms=4)], ['HC', 'MDD'], loc='lower center', ncol=2, bbox_to_anchor=(0.5, -0.04))
save(fig, 'Figure_6.png')

CHK = []
COHc = COH[['sid', 'label', 'n_signals_EC', 'period_EC']].copy(); COHc['period_EC'] = COHc.period_EC.astype(str).str.replace('.0', '', regex=False)
for c in ['EC', 'EO']:
    Fh = F[(F.dataset == 'HUSM') & (F.condition == c)].copy(); Fh['low_cluster'] = Fh.logpow_35_45 < -1.0
    Fh = Fh.merge(COHc[['sid', 'n_signals_EC', 'period_EC']], on='sid')
    ct = pd.crosstab([Fh.label, Fh.n_signals_EC], Fh.low_cluster); print(c, 'stored signals x low-bandwidth cluster\n', ct)
    CHK.append(dict(check='low cluster: n with 20 signals / n in cluster', cond=c, model='-', value=f"{int(((Fh.n_signals_EC == 20) & Fh.low_cluster).sum())}/{int(Fh.low_cluster.sum())}"))
    CHK.append(dict(check='controls in low cluster', cond=c, model='-', value=', '.join(Fh[(Fh.label == 0) & Fh.low_cluster].sid)))
    for m in MODELS:
        a = AVG[(m, 'HUSM', c)].merge(Fh, on=['sid', 'label'])
        hc = a[(a.label == 0) & ~a.low_cluster]; r, pv = spearmanr(hc.p, hc.logpow_35_45)
        CHK.append(dict(check='rho HC normal-bandwidth only, 35-45 vs 20-30', cond=c, model=m, value=f'{r:.2f} (p={pv:.3f}, n={len(hc)})'))
        hc = a[a.label == 0]; r, pv = spearmanr(hc.p, np.log(hc.line_ratio))
        CHK.append(dict(check='rho HC, line-noise ratio', cond=c, model=m, value=f'{r:.2f} (p={pv:.3f}, n={len(hc)})'))
        for name, q in [('20-signal recordings', a[a.n_signals_EC == 20]), ('2013 recordings', a[a.period_EC == '2013']), ('normal-bandwidth cluster', a[~a.low_cluster])]:
            n1, n0 = int(q.label.sum()), int((q.label == 0).sum())
            CHK.append(dict(check=f'AUROC within {name}', cond=c, model=m, value=f'{auc(q.label.values, q.p.values):.2f} (MDD {n1} / HC {n0})' if min(n1, n0) >= 3 else f'n.a. (MDD {n1} / HC {n0})'))
        mn = a[(a.label == 1) & ~a.low_cluster]
        CHK.append(dict(check='MDD with normal bandwidth: p (min-max), n called MDD', cond=c, model=m, value=f'{mn.p.min():.2f}-{mn.p.max():.2f}, {int((mn.p >= .5).sum())}/{len(mn)}'))
CHK = pd.DataFrame(CHK); CHK.to_csv(f'{OUT}/husm_shortcut_checks.csv', index=False); print(CHK.to_string())

N3 = []
for (m, s, t), g in P3.groupby(['model', 'source', 'target']):
    y, p = g.label.values, g.p.values
    ba = boot(y, p, auc)
    N3.append(dict(model=m, source=s, target=t, n=len(g), auroc=auc(y, p), auroc_lo=ba[0], auroc_hi=ba[1],
                   bal_acc=bacc(y, p), share_pred_mdd=(p >= 0.5).mean(), p_min=p.min(), p_max=p.max()))
N3 = pd.DataFrame(N3).round(3); N3['chance_in_ci'] = (N3.auroc_lo <= 0.5) & (N3.auroc_hi >= 0.5); N3.to_csv(f'{OUT}/crossdataset_metrics.csv', index=False); print(N3.to_string())
m3 = [m for m in MODELS if m in set(N3.model)]; dsl = ['HUSM', 'MODMA', 'PREDCT']
fig, axs = plt.subplots(1, len(m3), figsize=(7.2, 2.6), gridspec_kw=dict(wspace=0.08))
for k, m in enumerate(m3):
    ax = axs[k]; M = np.full((3, 3), np.nan)
    for i, s in enumerate(dsl):
        for j, t in enumerate(dsl):
            r = N3[(N3.model == m) & (N3.source == s) & (N3.target == t)]
            if len(r):
                r = r.iloc[0]; M[i, j] = r.auroc
                ax.text(j, i, f"{r.auroc:.2f}{'' if r.chance_in_ci else '*'}\n({r.auroc_lo:.2f}–{r.auroc_hi:.2f})", ha='center', va='center', fontsize=6,
                        color='white' if abs(r.auroc - 0.5) > 0.25 else 'black')
    im = ax.imshow(M, cmap='RdBu_r', vmin=0.1, vmax=0.9)
    ax.set_xticks(range(3)); ax.set_xticklabels([DSN[d] for d in dsl], fontsize=7); ax.set_yticks(range(3)); ax.set_yticklabels([DSN[d] for d in dsl] if k == 0 else [], fontsize=7)
    ax.set_xlabel('Test dataset'); ax.set_title(NAMES[m]); ax.spines[:].set_visible(False)
    if k == 0: ax.set_ylabel('Training dataset')
cb = fig.colorbar(im, ax=axs, fraction=0.02, pad=0.02); cb.set_label('Subject AUROC')
save(fig, 'Figure_7.png')

R3 = []
Fe = F[(F.dataset == 'HUSM') & (F.condition == 'EC')][['sid', 'rolloff_hz', 'logpow_35_45']]
for m in m3:
    g = P3[(P3.model == m) & (P3.source == 'PREDCT') & (P3.target == 'HUSM')].merge(Fe, on='sid')
    for var in ['rolloff_hz', 'logpow_35_45']:
        for gr, q in [('all', g), ('HC', g[g.label == 0]), ('MDD', g[g.label == 1])]:
            q = q.dropna(subset=[var]); r, pv = spearmanr(q.p, q[var]); R3.append(dict(model=m, var=var, group=gr, n=len(q), rho=round(r, 3), p=round(pv, 4)))
R3 = pd.DataFrame(R3); R3.to_csv(f'{OUT}/transfer_predct_to_husm_vs_bandwidth.csv', index=False); print(R3.to_string())
fig, axs = plt.subplots(1, len(m3), figsize=(7.2, 2.5), sharey=True, gridspec_kw=dict(wspace=0.12))
for k, m in enumerate(m3):
    ax = axs[k]; g = P3[(P3.model == m) & (P3.source == 'PREDCT') & (P3.target == 'HUSM')].merge(Fe, on='sid')
    for lbl, mk in [(0, 'o'), (1, 's')]:
        q = g[g.label == lbl]; ax.scatter(q.logpow_35_45, q.p, s=9, marker=mk, color=GC[lbl], alpha=0.8)
    rr = R3[(R3.model == m) & (R3['var'] == 'logpow_35_45')].set_index('group')
    ax.set_title(f"{NAMES[m]}\nρ HC {rr.loc['HC', 'rho']:.2f}, MDD {rr.loc['MDD', 'rho']:.2f}".replace('-', '−')); ax.set_xlabel('35–45 vs 20–30 Hz (log)')
    letter(ax, 'abc'[k], dx=-0.2 if k == 0 else -0.08, dy=1.22)
axs[0].set_ylabel('MDD probability on HUSM')
fig.legend([Line2D([], [], marker='o', ls='', color=GC[0], ms=4), Line2D([], [], marker='s', ls='', color=GC[1], ms=4)], ['HUSM HC', 'HUSM MDD'], loc='lower center', ncol=2, bbox_to_anchor=(0.5, -0.2))
save(fig, 'Figure_8.png')

VL = {'n_segments': 'Segments (n)', 'share_seg_p2p_gt500': 'Share of segments >500 µV', 'median_seg_p2p': 'Median peak-to-peak (µV)',
      'line_noise_ratio_log': 'Line-noise ratio (log)', 'n_stored_signals': 'Stored signals (n)', 'emg_proxy_logpow_30_45_edge': 'Muscle proxy, 30-45 Hz (log)',
      'eog_proxy_logpow_1_4_fp': 'Ocular proxy, 1-4 Hz (log)', 'age': 'Age (years)', 'sex': 'Sex', 'education_y': 'Education (years)',
      'stai_clinical': 'STAI (clinical scale)', 'recording_period': 'Recording period'}
t4 = C[C.variable.isin(VL) & C.p.notna()].copy(); t4['variable'] = t4.variable.map(VL)
t4[['dataset', 'condition', 'variable', 'kind', 'n', 'mean_label1', 'mean_label0', 'auroc', 'ci_lo', 'ci_hi', 'q_fdr']].to_csv(f'{OUT}/table4_nonbrain.csv', index=False)
E[['dataset', 'condition', 'sid_a', 'sid_b', 'n_samples_a', 'best_lag_samples', 'peak_xcorr_ch0', 'max_abs_diff_uV', 'identical']].to_csv(f'{OUT}/table5_identical_recordings.csv', index=False)
dup = []
for m in MODELS:
    for c in ['EC', 'EO']:
        a = AVG[(m, 'HUSM', c)]; ok = (a.p >= 0.5).astype(int) == a.label; isd = a.sid.isin(DUPLICATES)
        dup.append(dict(model=m, cond=c, acc_duplicates=round(100 * ok[isd].mean(), 1), acc_rest=round(100 * ok[~isd].mean(), 1), n_dup=int(isd.sum())))
dup = pd.DataFrame(dup); dup.to_csv(f'{OUT}/duplicate_subject_accuracy.csv', index=False); print(dup.to_string())
lines = ['Summary of numbers', f'Step-2 run {A.n1_id.iloc[0]}; step-3 runs ' + ', '.join(f'{m} {S[m].n2_id.iloc[0]}' for m in MODELS)]
for (d, c), (nf, nt, dmax) in EFF.items(): lines.append(f'Effect map {d} {c}: {nf}/{nt} FDR cells, largest d {dmax:.2f}')
lines.append(f"Transfer PRED+CT->HUSM probability range: {N3[(N3.source == 'PREDCT') & (N3.target == 'HUSM')][['p_min', 'p_max']].values.tolist()}")
lines.append(f'Transfers with chance inside the CI: {int(N3.chance_in_ci.sum())} of {len(N3)}')
open(f'{OUT}/summary.txt', 'w').write('\n'.join(lines) + '\n'); print('\n'.join(lines))
