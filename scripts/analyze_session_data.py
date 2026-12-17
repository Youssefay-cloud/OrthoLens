"""
OrthoLens - CSV Data Ingestion & Session Analysis
Reads any CSV with the columns knee_angle_deg and audio_strain_db. The bundled
data/sample_rehab_data.csv is a small hand-made sample (not real patient data).
Public datasets such as those on Kaggle can be converted to this layout.
"""

import csv
import math
import os


def calculate_joint_angle(a, b, c):
    """Calculate angle (in degrees) at joint b given 2D coordinates a, b, c."""
    ba = (a[0] - b[0], a[1] - b[1])
    bc = (c[0] - b[0], c[1] - b[1])
    dot = ba[0] * bc[0] + ba[1] * bc[1]
    mag = math.hypot(*ba) * math.hypot(*bc)
    if mag == 0:
        return 0.0
    cos_angle = max(-1.0, min(1.0, dot / mag))
    return round(math.degrees(math.acos(cos_angle)), 2)


def analyze_csv_session(csv_path):
    """Read CSV knee-angle and strain readings and compute session KPIs."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset file not found: {csv_path}")

    rows = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    valid_reps = 0
    risk_alerts = 0
    accuracies = []
    lowest, strained = None, False

    # One rep = bend below 140 degrees, then straighten above 160 (same as app.js)
    for r in rows:
        angle = float(r["knee_angle_deg"])
        strained = strained or float(r["audio_strain_db"]) > 52.0

        if angle < 140.0:
            lowest = angle if lowest is None else min(lowest, angle)
        elif angle > 160.0 and lowest is not None:
            risk = lowest < 75.0 or strained
            accuracies.append(max(45.0, 100.0 - abs(lowest - 90.0) * 0.65))
            risk_alerts += risk
            valid_reps += not risk and 80.0 <= lowest <= 105.0
            lowest, strained = None, False

    avg_accuracy = round(sum(accuracies) / len(accuracies), 1) if accuracies else 0.0
    return {
        "total_frames": len(rows),
        "total_attempts": len(accuracies),
        "valid_reps": valid_reps,
        "risk_alerts": risk_alerts,
        "average_accuracy": avg_accuracy,
        "clinician_flag": risk_alerts >= 1 or bool(accuracies) and avg_accuracy < 75.0,
    }


if __name__ == "__main__":
    sample_file = os.path.join(os.path.dirname(__file__), "..", "data", "sample_rehab_data.csv")
    summary = analyze_csv_session(sample_file)
    print("OrthoLens Sample Data Analysis Summary:")
    for k, v in summary.items():
        print(f"  - {k}: {v}")
