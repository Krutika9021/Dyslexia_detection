"""
Smoke test for the Dyslexia Detection live API.

Starts against a running server (default 127.0.0.1:8077) and drives one
realistic assessment through POST /save-data, then reads it back via
GET /my-result/{session_id}.

Run the server first, e.g.:
    PYTHONUTF8=1 venv/Scripts/python.exe -m uvicorn src.server:app --port 8077

Then:
    venv/Scripts/python.exe test_gaze.py
"""
import json
import uuid

import requests

# The live FastAPI server (src/server.py) binds 127.0.0.1:8077.
API_BASE = "http://127.0.0.1:8077"

# Simulate a gaze stream of (x, y, timestamp) points.
def generate_fake_gaze_stream(num_points=50):
    gaze_stream = []
    ts = 0.0
    x, y = 100, 200
    for _ in range(num_points):
        gaze_stream.append([round(x, 1), round(y, 1), round(ts, 3)])
        x += 3.1
        y += 1.7
        ts += 0.08
    return gaze_stream


def build_payload():
    """A 15-field payload matching what src/ml_detector.extract_features reads."""
    session_id = f"test_{uuid.uuid4().hex[:12]}"
    return {
        "session_id": session_id,
        "name": "Gaze Test Student",
        "age": 10,
        "grade": 5,
        "language": "en",
        "family_history": 1,
        "score": 3,
        "total": 10,
        "gaze_stream": generate_fake_gaze_stream(50),
        "errors": [
            {"word": "the", "type": "omission", "t": 1200},
            {"word": "cat", "type": "substitution", "t": 4300},
            {"word": "dog", "type": "reversal", "t": 7800},
        ],
        "fixation_stats": {"mean_duration": 480.5, "count": 42},
        "saccade_stats": {"mean_amplitude": 2.4},
        "regressions": {"count": 9},
        "reading_speed_wpm": 72.0,
        "scanpath_entropy": 3.4,
        "total_reading_time_ms": 18200,
        "device_metadata": {
            "device_type": "Laptop",
            "screen_width": 1920,
            "screen_height": 1080,
        },
        "calibration_data": {"calibration_quality": 0.95},
    }


def main():
    payload = build_payload()
    session_id = payload["session_id"]

    print(f"POST {API_BASE}/save-data  (session_id={session_id})")
    resp = requests.post(f"{API_BASE}/save-data", json=payload, timeout=30)
    if resp.status_code != 200:
        print(f"save-data FAILED ({resp.status_code}): {resp.text}")
        raise SystemExit(1)
    save = resp.json()
    print(json.dumps(save, indent=2))

    print(f"\nGET {API_BASE}/my-result/{session_id}")
    got = requests.get(f"{API_BASE}/my-result/{session_id}", timeout=30)
    if got.status_code != 200:
        print(f"my-result FAILED ({got.status_code}): {got.text}")
        raise SystemExit(1)
    result = got.json()
    print(json.dumps(result.get("ml_detection", {}), indent=2))

    print(f"\nRisk: {result.get('risk')}  "
          f"(risk_score={result.get('ml_detection', {}).get('risk_score')}, "
          f"method={result.get('ml_detection', {}).get('method')})")
    print("Gaze test PASSED")


if __name__ == "__main__":
    main()
