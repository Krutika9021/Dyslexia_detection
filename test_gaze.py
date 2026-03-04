import requests
import time
import random

# ---------------------------------
# Configuration
# ---------------------------------
API_URL = "http://127.0.0.1:8000/predict_features"

# Simulate gaze data (x, y, timestamp)
def generate_fake_gaze_stream(num_points=50):
    gaze_stream = []
    ts = 0.0
    x, y = 100, 200  # starting position

    for _ in range(num_points):
        # Random small movement
        x += random.uniform(-5, 5)
        y += random.uniform(-5, 5)
        ts += random.uniform(0.05, 0.15)  # time increment in seconds
        gaze_stream.append([x, y, ts])

    return gaze_stream

# ---------------------------------
# Simulate student/session info
# ---------------------------------
payload = {
    "gaze_stream": generate_fake_gaze_stream(50),
    "age": 10,
    "grade": 5,
    "language": "en",
    "device_type": "pc",
    "family_history": 0,
    "calibration_quality": 0.95
}

# ---------------------------------
# Send request to FastAPI server
# ---------------------------------
response = requests.post(API_URL, json=payload)

# Print results
if response.status_code == 200:
    print("✅ Server response:")
    print(response.json())
else:
    print("❌ Request failed:", response.status_code, response.text)
