# Dyslexia Detection System

Browser-based reading screening that estimates dyslexia risk from **gaze behaviour**
(fixations, saccades, regressions, scanpath entropy, reading speed) plus simple
accuracy data. A FastAPI backend runs a Gradient Boosting model per assessment and
serves a 5-page web UI (start → calibration → assessment → dashboard → admin).

## Highlights

- **Real-data grounding** — one of the two shipped models is trained on the
  public [ETDD70 eye-tracking dataset](data/ETDD70/README.md) (70 Czech
  children, 35 dyslexic / 35 typical; CC-BY 4.0), not just synthetic data.
- **Two-model design**
  | Model | File | Input | Purpose |
  |---|---|---|---|
  | Live browser model | `models/gb_eye_pipeline.pkl` | 15-field payload sent by the web UI | Real-time screening in the app |
  | ETDD70 model | `models/etdd70_pipeline.pkl` | 126 per-task/per-ROI features | Evaluation on real eye-tracking data, via `ml_detector.DyslexiaMLDetector.predict_etdd70()` |
- Both models are committed, so **no training step is required** to run the app.
- Rule-based fallback keeps the app working even if a model fails to load.

## Quick start

```bash
git clone <this-repo>
cd Dyslexia_detection
python -m venv venv
venv\Scripts\Activate.ps1          # Windows PowerShell
pip install -r requirements.txt
python -m uvicorn src.server:app --host 127.0.0.1 --port 8077
```

Then open **http://127.0.0.1:8077/static/index.html**.

The UI uses `webgazer.js` for webcam-based gaze estimation — no physical
eye-tracker needed.

Full setup notes: [GET_STARTED.md](GET_STARTED.md).

## API

| Method | Path | Description |
|---|---|---|
| `POST` | `/save-data` | Run the assessment, save result, return risk |
| `GET`  | `/my-result/{session_id}` | Fetch a student's saved result |
| `GET`  | `/list-results` | Admin listing (requires `X-Admin: true`) |
| `GET`  | `/result/{file_name}` | Admin view of one result file |
| `GET`  | `/docs` | FastAPI interactive docs |

`POST /save-data` accepts the browser payload (name, age, grade, score,
`gaze_stream`, `fixation_stats`, `saccade_stats`, `regressions`,
`reading_speed_wpm`, `scanpath_entropy`, …) and returns
`{ risk, risk_score, confidence, detection_method, ml_prediction }`.

## Automated test

With the server running:

```bash
python test_gaze.py
```

Posts a simulated assessment to `/save-data` and reads it back via
`/my-result/{session_id}`.

## Project structure

```
src/
  server.py            # FastAPI app (API + /static web UI)
  ml_detector.py       # model loading + predict() + predict_etdd70()
  process_gaze.py      # gaze-stream feature derivation
  web/                 # browser UI served under /static
  train_live_model.py  # rebuild models/gb_eye_pipeline.pkl
  train_etdd70_model.py# rebuild models/etdd70_pipeline.pkl
  build_etdd70_dataset.py
models/                # committed model pickles + metrics JSONs
data/
  ETDD70/              # ETDD70 feature/label CSVs + README (raw data git-ignored)
  results/ sessions/   # runtime output (git-ignored)
```

## Data provenance

**ETDD70** — Dostalova, M., et al. (2024). Eye-tracking data on 70 children.
Zenodo, CC-BY 4.0. https://doi.org/10.5281/zenodo.13332134
(see `data/ETDD70/README.md` for the full citation and re-download notes).

## Cross-validated results (5-fold stratified)

| Model | Accuracy | F1 | ROC AUC |
|---|---|---|---|
| ETDD70 (real data, 70 subjects) | 0.857 | 0.853 | 0.894 |
| Live browser model (1500-row synthetic set) | 0.991 | 0.979 | 0.995 |

## Screenshots

![index.html](docs/images/index.html.png)
![calibration.html](docs/images/calibration.html.png)
![assessment.html](docs/images/assessment.html.png)
![dashboard.html](docs/images/dashboard.html.png)
![admin.html](docs/images/admin.html.png)
