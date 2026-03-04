import os, json
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SESSIONS_DIR = os.path.join(BASE_DIR, "../data/sessions")
OUT_CSV = os.path.join(BASE_DIR, "../data/training_from_sessions.csv")

rows = []

for file in os.listdir(SESSIONS_DIR):
    if not file.endswith(".json"):
        continue

    with open(os.path.join(SESSIONS_DIR, file), "r", encoding="utf-8") as f:
        s = json.load(f)

    try:
        errors_count = len(s.get("errors", []))
        total_q = len(s.get("task_timestamps", [])) // 2
        accuracy = (total_q - errors_count) / total_q if total_q > 0 else None
        reading_speed = s.get("reading_speed_wpm")

        if accuracy is None or reading_speed is None:
            continue

        presence_of_dyslexia = int(
            accuracy < 0.6 and reading_speed < 100
        )

        rows.append({
            "age": int(s["age"]),
            "grade": int(s["grade"]),
            "reading_speed_wpm": reading_speed,
            "accuracy": accuracy,
            "errors_count": errors_count,
            "fixation_mean_duration": s["fixation_stats"]["mean_duration"],
            "fixation_count": s["fixation_stats"]["count"],
            "saccade_mean_amplitude": s["saccade_stats"]["mean_amplitude"],
            "saccade_mean_velocity": s["saccade_stats"]["mean_velocity"],
            "scanpath_entropy": s["scanpath_entropy"],
            "total_reading_time_ms": s["total_reading_time_ms"],
            "presence_of_dyslexia": presence_of_dyslexia
        })

    except Exception as e:
        print(f"Skipping {file}: {e}")

df = pd.DataFrame(rows)
df.to_csv(OUT_CSV, index=False)

print("✅ Dataset built")
print("Rows:", len(df))
print(df.head())
