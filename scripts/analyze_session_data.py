"""
OrthoLens - CSV Data Ingestion & Session Analysis

Supports two CSV layouts:
1. OrthoLens schema: knee_angle_deg (+ optional audio_strain_db). The bundled
   data/sample_rehab_data.csv is a small hand-made sample (not real patient data).
2. Kaggle "Squat Exercise Pose Dataset" schema: right_knee_angle, label,
   video_file, frame. Labels 0 (Correct squat) and 1 (Shallow squat) are
   analyzed and reported with requested codes 0 (correct) and 10 (shallow).
"""

import csv
import math
import os
import sys

# Kaggle label -> requested output code / readable name
KAGGLE_LABEL_CODES = {"0": 0, "1": 10}  # 0 = correct, 10 = shallow
KAGGLE_LABEL_NAMES = {"0": "Correct squat", "1": "Shallow squat"}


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


def analyze_kaggle_squat(csv_path):
    """Analyze Kaggle squat data using right_knee_angle, labels 0 (correct) and 1 (shallow)."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset file not found: {csv_path}")

    grouped = {}
    rows = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            label = row["label"].strip()
            if label not in KAGGLE_LABEL_CODES:
                continue
            rows.append(row)
            grouped.setdefault((row["video_file"], label), []).append(row)

    if not rows:
        raise ValueError("No rows found for labels 0 (correct) or 1 (shallow).")

    def mean_angle(label):
        vals = [float(r["right_knee_angle"]) for r in rows if r["label"].strip() == label]
        return round(sum(vals) / len(vals), 2) if vals else 0.0

    # Rep analysis with video-calibrated squat profile (same logic as app.js):
    # standing = p90, bend/straighten from p10-p90 span, depth threshold = midpoint
    # between correct (label 0) and shallow (label 1) median bottom angles.
    def sorted_seq(label_seq):
        return sorted(label_seq, key=lambda r: float(r["frame"]))

    def bottoms_for(seq):
        angles = sorted(float(r["right_knee_angle"]) for r in seq)
        n = len(angles)
        if not n:
            return [], 0.0
        standing = angles[int(0.9 * (n - 1))]
        low_ref = angles[int(0.1 * (n - 1))]
        span = max(standing - low_ref, 1.0)
        bend = standing - 0.35 * span
        straighten = standing - 0.10 * span
        bottoms = []
        low = None
        for r in seq:
            angle = float(r["right_knee_angle"])
            if angle < bend:
                low = angle if low is None else min(low, angle)
            elif angle > straighten and low is not None:
                bottoms.append(low)
                low = None
        return bottoms, standing

    def median(vals):
        s = sorted(vals)
        m = len(s) // 2
        return s[m] if len(s) % 2 else (s[m - 1] + s[m]) / 2

    grouped_ordered = {k: sorted_seq(v) for k, v in grouped.items()}
    calibrations = {}
    for video in sorted(set(r["video_file"] for r in rows)):
        c_bottoms, _ = bottoms_for(grouped_ordered.get((video, "0"), []))
        s_bottoms, _ = bottoms_for(grouped_ordered.get((video, "1"), []))
        if c_bottoms and s_bottoms:
            c_med, s_med = median(c_bottoms), median(s_bottoms)
            calibrations[video] = ((c_med + s_med) / 2.0, c_med)

    valid_reps = 0
    shallow_reps = 0
    risk_alerts = 0
    accuracies = []
    attempts = 0
    for (video, _label), seq in sorted(grouped_ordered.items()):
        bottoms, standing = bottoms_for(seq)
        if not bottoms:
            continue
        threshold, ideal = calibrations.get(video, (standing * 0.25, standing * 0.20))
        for lowest in bottoms:
            risk = lowest < standing * 0.08
            valid = (not risk) and lowest <= threshold
            accuracies.append(max(45.0, 100.0 - 2.0 * abs(lowest - ideal)))
            risk_alerts += risk
            valid_reps += valid
            shallow_reps += (not risk) and (not valid)
            attempts += 1

    all_angles = [float(r["right_knee_angle"]) for r in rows]
    return {
        "dataset": "Kaggle Squat Exercise Pose Dataset (right_knee_angle)",
        "label_mapping": "0 = Correct squat, 10 = Shallow squat",
        "profile": "video-calibrated squat profile (midpoint of correct/shallow median bottoms)",
        "selected_frames": len(rows),
        "videos": len(set(r["video_file"] for r in rows)),
        "average_knee_angle": round(sum(all_angles) / len(all_angles), 2),
        "average_knee_angle_correct_0": mean_angle("0"),
        "average_knee_angle_shallow_10": mean_angle("1"),
        "total_attempts": attempts,
        "correct_reps": valid_reps,
        "shallow_reps": shallow_reps,
        "risk_alerts": risk_alerts,
        "average_accuracy": round(sum(accuracies) / len(accuracies), 1) if accuracies else 0.0,
    }


if __name__ == "__main__":
    default_file = os.path.join(os.path.dirname(__file__), "..", "data", "sample_rehab_data.csv")
    csv_path = sys.argv[1] if len(sys.argv) > 1 else default_file

    with open(csv_path, "r", encoding="utf-8") as f:
        headers = next(csv.reader(f))

    if "right_knee_angle" in headers:
        summary = analyze_kaggle_squat(csv_path)
        print("OrthoLens Kaggle Squat Data Analysis Summary:")
    else:
        summary = analyze_csv_session(csv_path)
        print("OrthoLens Sample Data Analysis Summary:")
    for k, v in summary.items():
        print(f"  - {k}: {v}")
