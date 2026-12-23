"""
Build a per-subject feature table from the real ETDD70 eye-tracking dataset.

Source: Dostalova et al. 2024, "ETDD70: Eye-Tracking Dyslexia Dataset"
        (Zenodo, CC-BY 4.0) - 70 Czech children (35 dyslexic / 35 non-dyslexic),
        9-10 years, three reading tasks (syllables, natural text, pseudo-text).

Input:  data/ETDD70/data/Subject_*.csv   (fixations / saccades / metrics per task)
        data/ETDD70/etdd70_labels.csv    (subject_id, class_id, label)
Output: data/ETDD70/etdd70_features.csv  (70 rows x ~30 aggregated features + label)

Run:  venv/Scripts/python src/build_etdd70_dataset.py
"""
import os
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
ETDD = os.path.join(BASE, "..", "data", "ETDD70")
DATA_DIR = os.path.join(ETDD, "data")
LABELS = os.path.join(ETDD, "etdd70_labels.csv")
OUT = os.path.join(ETDD, "etdd70_features.csv")

TASKS = ["T1_Syllables", "T4_Meaningful_Text", "T5_Pseudo_Text"]

# metric columns aggregated (mean + std) across a subject's rows
METRIC_COLS = [
    "n_fix_trial", "sum_fix_dur_trial", "dwell_time_trial", "mean_fix_dur_trial",
    "n_sacc_trial", "mean_sacc_dur_trial", "mean_sacc_ampl_trial",
    "ratio_progress_regress_trial",
    "n_regress_trial", "n_between_line_regress_trial", "n_within_line_regress_trial",
    "n_progress_trial", "n_transit_trial",
    "dwell_time_aoi", "mean_fix_dur_aoi", "skipped_aoi",
    "first_fix_dur_aoi", "dwell_time_rereading_aoi", "n_revisits_aoi",
]


def load_metrics(path, task):
    df = pd.read_csv(path)
    return df[df["task"] == task] if "task" in df.columns else df


def main():
    labels = pd.read_csv(LABELS)
    subjects = {r.subject_id: int(r.class_id) for r in labels.itertuples(index=False)}

    rows = []
    for sid, label in subjects.items():
        feats = {"subject_id": sid, "dyslexia": label}
        for task in TASKS:
            path = os.path.join(DATA_DIR, f"Subject_{sid}_{task}_metrics.csv")
            m = pd.read_csv(path) if os.path.exists(path) else None
            if m is None or m.empty:
                continue
            # trial-level rows: whole-reading-task statistics (aoi == "" or first block)
            trial = m[m["aoi"].isna() | (m["aoi"].astype(str) == "")]
            roi = m[m["aoi"].notna() & (m["aoi"].astype(str) != "")]
            t = trial if len(trial) else m
            for col in METRIC_COLS:
                if col in t.columns:
                    feats[f"{col}_mean_{task}"] = t[col].mean()
                    feats[f"{col}_std_{task}"] = t[col].std(ddof=0)
            # fixation-level features from the raw fixation streams
            fpath = os.path.join(DATA_DIR, f"Subject_{sid}_{task}_fixations.csv")
            if os.path.exists(fpath):
                f = pd.read_csv(fpath)
                feats[f"n_fixations_{task}"] = len(f)
                if {"duration_ms"} <= set(f.columns):
                    feats[f"mean_fixation_duration_ms_{task}"] = f["duration_ms"].mean()
                    feats[f"max_fixation_duration_ms_{task}"] = f["duration_ms"].max()
                if {"start_ms", "end_ms"} <= set(f.columns):
                    feats[f"total_reading_time_s_{task}"] = (
                        f["end_ms"].max() - f["start_ms"].min()
                    ) / 1000.0
        rows.append(feats)

    df = pd.DataFrame(rows).set_index("subject_id")
    # fill missing aggregates with 0 so every subject has the same columns
    df = df.fillna(0.0)
    df.to_csv(OUT)
    print(f"Built {len(df)} subjects x {df.shape[1]-1} features -> {os.path.abspath(OUT)}")
    print(f"   label balance: {df['dyslexia'].value_counts().to_dict()}")
    return OUT


if __name__ == "__main__":
    main()
