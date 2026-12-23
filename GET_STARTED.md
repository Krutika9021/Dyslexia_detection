# Get Started – Dyslexia Detection System

This guide explains how to set up and run the project locally.

---

# Important: Virtual Environment (venv)

The `venv/` folder is **NOT included in Git** (it is ignored in `.gitignore`).
This means:

* ✅ No clone conflicts
* Each developer creates their own virtual environment locally
* Dependencies are installed from `requirements.txt`

👉 Never commit the `venv/` folder.

> The two ML models (`models/gb_eye_pipeline.pkl`, `models/etdd70_pipeline.pkl`)
> **are committed**, so you can run the app without any training. Only
> re-train if you want to regenerate them.

---

# 1. Get the Project

```bash
git clone <your-repo-url>
cd <project-folder>
```

---

# 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

### Windows (PowerShell)

```powershell
venv\Scripts\Activate.ps1
```

If PowerShell blocks activation with "running scripts is disabled", run once:

```powershell
Set-ExecutionPolicy -Scope Process Unrestricted
venv\Scripts\Activate.ps1
```

### Mac / Linux

```bash
source venv/bin/activate
```

You should now see `(venv)` in your terminal.

---

# 3. Install Dependencies

```bash
pip install -r requirements.txt
```

`requirements.txt` pins the exact versions the project was built against:
fastapi, uvicorn, scikit-learn, numpy, pandas, scipy, requests, httpx.

---

# 4. Start the FastAPI Server

From the **project root** directory:

```bash
python -m uvicorn src.server:app --host 127.0.0.1 --port 8077
```

You should see both models load and then:

```
Uvicorn running on http://127.0.0.1:8077
```

> ⚠️ The web UI lives under `/static`. Opening bare `http://127.0.0.1:8077`
> returns a JSON welcome message — the app is at **`http://127.0.0.1:8077/static/index.html`**.

---

# 5. Open in Browser

```
http://127.0.0.1:8077/static/index.html
```

Flow: **Start** (name/age/grade) → calibration → assessment → result/dashboard.

| Page | URL |
|------|-----|
| Start | `http://127.0.0.1:8077/static/index.html` |
| Admin dashboard | `http://127.0.0.1:8077/static/admin.html` |
| FastAPI docs | `http://127.0.0.1:8077/docs` |

The UI uses `webgazer.js` (webcam-based gaze estimation), so no physical
eye-tracker is required.

---

# 6. Run the Automated Smoke Test *(optional, second terminal)*

With the server from step 4 still running:

```bash
python test_gaze.py
```

It POSTs one simulated assessment to `POST /save-data` on port 8077 and
prints the risk result.

---

# 7. Re-train the Models *(optional — only if the `.pkl` files are missing)*

Two models ship with the repo:

| Model | File | Schema | Trained from |
|-------|------|--------|--------------|
| Live web-app model | `models/gb_eye_pipeline.pkl` | 15 browser fields | `data/synthetic_eye_dyslexia_dataset.csv` |
| Real-data model | `models/etdd70_pipeline.pkl` | 126 ETDD70 features | `data/ETDD70/etdd70_features.csv` + `etdd70_labels.csv` |

Rebuild them:

```bash
python src/train_live_model.py       # -> models/gb_eye_pipeline.pkl
python src/train_etdd70_model.py     # -> models/etdd70_pipeline.pkl
```

The ETDD70 feature CSVs are committed, so no re-download is needed for
training. To regenerate the *raw* ETDD70 dataset from the public Zenodo
download, see `data/ETDD70/README.md`.

---

# 🛠️ Common Issues & Fixes

### `ModuleNotFoundError`
Run commands from the project root, with the venv activated.

### `No module named '_loss'` when loading a model
The model pickles were built under scikit-learn 1.10.0. Make sure you
installed from `requirements.txt` (that version), then re-run:

```bash
python src/train_live_model.py
python src/train_etdd70_model.py
```

### Port already in use

```bash
python -m uvicorn src.server:app --host 127.0.0.1 --port 8078
```

(Update the port in `test_gaze.py` to match if you run it.)

### Blank page / results not saving
You opened bare `http://127.0.0.1:8077` instead of the UI. Use
`http://127.0.0.1:8077/static/index.html`.

---

# 📁 Project Structure

```
Dyslexia_detection/
├── GET_STARTED.md
├── requirements.txt
├── .gitignore
├── test_gaze.py                 # smoke test for the running API
├── PROJECT_DOCUMENTATION.md
├── src/
│   ├── server.py                # FastAPI app (API + /static web UI)
│   ├── ml_detector.py           # two-model inference (live + ETDD70)
│   ├── process_gaze.py
│   ├── train_live_model.py      # rebuild gb_eye_pipeline.pkl
│   ├── train_etdd70_model.py    # rebuild etdd70_pipeline.pkl
│   ├── build_etdd70_dataset.py  # ETDD70 features from raw data
│   ├── build_training_dataset.py
│   └── web/                    # browser UI (served under /static)
├── models/
│   ├── gb_eye_pipeline.pkl      # 15-field live model (committed)
│   ├── etdd70_pipeline.pkl      # 126-field real-data model (committed)
│   ├── etdd70_metrics.json
│   └── live_metrics.json
└── data/
    ├── synthetic_eye_dyslexia_dataset.csv
    ├── ETDD70/                 # derived CSVs + README committed;
    │                           # raw bulk data is git-ignored (see .gitignore)
    ├── results/  sessions/     # runtime output (git-ignored)
```

---

# 🎯 Quick Start (Fastest Way)

```bash
python -m venv venv
venv\Scripts\Activate.ps1     # Windows
pip install -r requirements.txt
python -m uvicorn src.server:app --host 127.0.0.1 --port 8077
```

Then open **`http://127.0.0.1:8077/static/index.html`** → Done ✅
