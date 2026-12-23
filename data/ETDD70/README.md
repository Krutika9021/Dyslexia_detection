# ETDD70 Real-Data Folder

Real eye-tracking dataset used to train the **real-data** dyslexia classifier
(`models/etdd70_pipeline.pkl`). This folder is git-ignored; everything here is
re-downloadable — nothing is lost if deleted.

## Provenance

- **Dataset:** ETDD70 — 70 Czech children (35 dyslexic / 35 control, ages 9–10)
  completing 3 reading tasks (syllables, meaningful text, pseudo-words) while
  their eye movements were recorded at 250 Hz.
- **Source:** Zenodo record 17513247
  DOI: [10.5281/zenodo.13332134](https://doi.org/10.5281/zenodo.13332134)
- **Related paper:** Dostalova, Sedmidubsky et al., "An Eye-Tracking Dataset
  for Dyslexia Detection (ETDD70)", SISAP 2024.
- **License:** CC-BY 4.0 — attribution required if you reuse or redistribute:
  > Dostalova, Z., Sedmidubsky, D., et al. (2024). ETDD70: an eye-tracking
  > dataset for dyslexia detection. Zenodo. https://doi.org/10.5281/zenodo.13332134

## Contents

| Item | What it is |
|---|---|
| `data/Subject_XX_*_metrics.csv` | Per-subject gaze metrics (fixations, saccades, re-fixation, dwell time, regressions…) per task |
| `data/Subject_XX_*_fixations.csv` | Raw 250 Hz fixation-level gaze samples per trial |
| `rois.zip` | Regions of interest (word/line boxes) per task and stimulus |
| `fixation_images.zip` | Stimulus images with fixation traces overlaid |
| `tasks_stimuli.zip` | Stimuli used in the 3 reading tasks |
| `etdd70_labels.csv` | `subject_id, class_id, label` (label 1 = dyslexic) |
| `etdd70_README.md` | Original dataset README (per-subject CSV column reference) |
| `etdd70_features.csv` | **Generated** — 70 × 126 per-subject feature table (see below) |

## Regenerating the feature table

```bash
venv/Scripts/python src/build_etdd70_dataset.py
```

Reads every `data/Subject_*_{metrics,fixations}.csv` plus `etdd70_labels.csv`
and writes `etdd70_features.csv`: one row per subject, with mean+std
aggregates of the metric columns per task plus raw fixation/dwell/reading-time
counts.

## Training the real-data model

```bash
venv/Scripts/python src/train_etdd70_model.py
```

Trains `StandardScaler + GradientBoostingClassifier` with 5-fold stratified CV
and writes:

- `models/etdd70_pipeline.pkl` — the trained pipeline
- `models/etdd70_metrics.json` — CV metrics + top feature importances

Latest run: **accuracy 0.857, F1 0.853, ROC AUC 0.894** (confusion
`[[31,4],[6,29]]`).

## Re-downloading the raw dataset

```bash
# 1. Download the Zenodo archive
curl -L "https://zenodo.org/records/17513247" # pick the data file, or use the DOI's API
# 2. Extract into data/ETDD70/ (keep the same relative layout shown above)
```

If the whole folder is deleted, re-download the Zenodo release into a fresh
`data/ETDD70/` and re-run both scripts above.
