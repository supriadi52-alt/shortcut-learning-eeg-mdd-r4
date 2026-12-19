# Shortcut learning in EEG-based depression detection

Code and results for the article

> Supriadi, Y. I. Kurniawan, A. A. Ajhari, M. Pratama, W. Jatmiko.
> *Shortcut learning in EEG-based depression detection: an empirical evaluation.*
> Submitted to *Biomedical Signal Processing and Control*.

The study evaluates three public resting-state EEG datasets of major depressive disorder (MDD), HUSM, MODMA and PRED+CT,
together with four models (a band-power support vector machine, EEGNet, EEG Conformer and GCTNet). It measures which properties
other than depression-related brain activity separate patients from controls (subject identity, acquisition variables,
recording bandwidth, repeated recordings) and how strongly the models rely on them, within each dataset and across datasets.

## Repository structure

```
├── config.example.yaml        dataset folders and output folder (copy to config.yaml)
├── requirements.txt
├── src/shortcut_eeg/          package
│   ├── config.py              configuration and output folders
│   ├── models.py              EEGNet, EEG Conformer, GCTNet (PyTorch) and their optimiser settings
│   ├── svm.py                 band-power features and SVM with inner model selection
│   ├── common.py              band occlusion and batched prediction
│   ├── benchmark_worker.py    training worker of step 3
│   ├── transfer_worker.py     training worker of step 4
│   └── launcher.py            runs a task list on one worker per GPU
├── scripts/                   the five steps of the pipeline, run in order
├── tests/                     synthetic data and an end-to-end smoke test
├── results/                   outputs of the article's runs (tables and per-subject predictions)
└── figures/                   Figures 1-8 of the article
```

## Installation

```bash
git clone https://github.com/supriadi52-alt/shortcut-learning-eeg-mdd-r4.git
cd shortcut-learning-eeg-mdd-r4
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

A GPU is recommended for steps 3 and 4 (the article's runs used two NVIDIA T4 GPUs); every other step runs on a CPU.

## Data

No EEG data are included. Obtain the datasets from their providers:

| Dataset | Source | Access |
| --- | --- | --- |
| HUSM | Mumtaz, *MDD Patients and Healthy Controls EEG Data (New)*, figshare, [doi:10.6084/m9.figshare.4244171](https://doi.org/10.6084/m9.figshare.4244171); BIDS copy on NEMAR (nm000114), which this code reads | Public |
| MODMA | Cai et al., *Scientific Data* 9:178 (2022), [doi:10.1038/s41597-022-01211-x](https://doi.org/10.1038/s41597-022-01211-x); 128-channel resting EEG | On application, under the providers' data use agreement |
| PRED+CT | Cavanagh, OpenNeuro ds003478 v1.1.0, [doi:10.18112/openneuro.ds003478.v1.1.0](https://doi.org/10.18112/openneuro.ds003478.v1.1.0) | Public |

Then copy `config.example.yaml` to `config.yaml` and set the three dataset folders.

## Reproducing the results

Run the steps in order. Each step writes to its own folder under `output` (set in `config.yaml`) and reads the outputs of the
earlier steps from there. Every step is resumable.

| Step | Command | What it does | Hardware |
| --- | --- | --- | --- |
| 1 | `python scripts/01_prepare_data.py --config config.yaml` | Reads the datasets, applies the common preprocessing (linear detrend, 0.5-45 Hz zero-phase FIR, 250 Hz, non-overlapping 4-s segments, original reference), builds the cohorts, the subject-wise folds and the 19-channel map | CPU |
| 2 | `python scripts/02_dataset_analyses.py --config config.yaml` | Subject identification and ICC, group-effect maps, non-brain variables, negative controls, identity check of repeated recordings, recording bandwidth | CPU |
| 3 | `python scripts/03_benchmark.py --config config.yaml --model <MODEL>` for `SVM`, `EEGNet`, `EEGConformer`, `GCTNet` | Subject-wise 10-fold (seeds 0-2), segment-wise 10-fold and permuted-label runs, with test-time band occlusion | GPU (SVM: CPU) |
| 3b | `python scripts/03_benchmark.py --config config.yaml --model <MODEL> --long-segment` for `EEGNet`, `EEGConformer` | Segment-wise 10-fold with at most 300 epochs (patience 100) | GPU |
| 4 | `python scripts/04_cross_dataset.py --config config.yaml` | Training on one dataset and testing on another (eyes closed, 19 common channels) | GPU |
| 5 | `python scripts/05_figures_tables.py --config config.yaml` | Subject-level metrics, bootstrap intervals, permutation tests, the HUSM stratified checks, Figures 1-8 and the tables | CPU, about 20 s |

The outputs of steps 1-4 carry the protocol id `60274fb13e` of step 1, and every training run carries the run id of its
settings, so results from different settings are never mixed.

### Where each figure and table comes from

| Article | File (in `<output>/05_figures_tables`, copied to `results/05_figures_tables` and `figures/`) | Steps |
| --- | --- | --- |
| Table 1 | cohort tables of step 1 (`01_data/tables/cohort_<dataset>.csv`) | 1 |
| Table 3 | `table3_subjectwise_metrics.csv` | 3, 5 |
| Table 4 | `table4_nonbrain.csv` (from `C_nonbrain_association.csv` of step 2) | 2, 5 |
| Table 5 | `table5_identical_recordings.csv` | 2, 5 |
| Figure 1 | `Figure_1` and `figure1_values.csv` (accuracy under the three protocols) | 3, 3b, 5 |
| Figure 2 | `Figure_2` (subject identification, ICC, effective observations) | 2, 5 |
| Figure 3 | `Figure_3` (group-effect maps) | 2, 5 |
| Figure 4 | `Figure_4` (recording bandwidth, stored signals, recording period) | 1, 2, 5 |
| Figure 5 | `Figure_5` (negative controls) | 2, 5 |
| Figure 6 | `Figure_6`, `band_occlusion.csv`, `score_vs_bandwidth_husm.csv` | 2, 3, 5 |
| Figure 7 | `Figure_7`, `crossdataset_metrics.csv` | 4, 5 |
| Figure 8 | `Figure_8`, `transfer_predct_to_husm_vs_bandwidth.csv` | 2, 4, 5 |
| Numbers quoted in the text | `summary.txt`, `husm_shortcut_checks.csv`, `duplicate_subject_accuracy.csv` | 2, 3, 5 |

## Shared results

`results/` holds the outputs of the article's runs, so the numbers can be checked without the EEG data:

| Folder | Contents |
| --- | --- |
| `02_dataset_analyses/` | `A_subject_structure` (identification, ICC), `B_*` (group effects), `C_nonbrain_association`, `D_*` (negative controls), `E_identity_check`, `F_*` (recording bandwidth and line noise per subject) |
| `03_benchmark/` | per-subject predictions and summaries of the four models under every protocol and band occlusion |
| `03b_segment_long/` | per-subject predictions of the long segment-wise runs |
| `04_cross_dataset/` | per-subject predictions of every cross-dataset transfer |
| `05_figures_tables/` | the tables behind every figure and table, and `summary.txt` |

Subject identifiers are those of the public datasets. The cohort tables of step 1 are not shared, because they hold the
recording year (HUSM) or half-year (MODMA) of each subject; step 5 needs them for Figure 4 and the stratified checks, so
regenerating every figure requires running step 1 on the datasets. No name, date of birth or other personal field of any
dataset is used: of the HUSM EDF headers, only the technical fields (sampling rate, channel labels, length, number of stored
signals and the filter fields) are used.

## Smoke test

```bash
bash tests/run_smoke_test.sh
```

writes a small synthetic copy of the three datasets (same file formats) and runs steps 1-4 on it with short training, on a CPU,
in a few minutes. It checks that the pipeline runs end to end; its numbers mean nothing.

## Notes

- Models follow their published settings without hyperparameter search. Deviations forced by the common protocol: at most 100
  epochs with early stopping on the validation loss (patience 20) instead of 500 (EEGNet) or 2000 (EEG Conformer) epochs, no
  data augmentation for EEG Conformer, class-weighted cross-entropy, mixed precision on a GPU. GCTNet's input is resampled to
  100 Hz, as its kernels are defined at that rate; its number of attention heads, token dimension and positional embedding are
  not stated in the paper and were set as in `models.py`.
- The training loop retries a batch in float32 when its mixed-precision loss is not finite. The long segment-wise runs (step 3b)
  of the article were made with an earlier version of the loop without this retry; the retry changes nothing for a batch whose
  loss is finite.
- Results of deep models depend on the GPU, the CUDA and PyTorch versions and the number of workers; rerunning reproduces them
  closely but not bit for bit.

## Licence

Code: MIT (`LICENSE`). Results tables: CC BY 4.0.

## Citation

See `CITATION.cff`. The article reference will be added on publication.
