# OrthoLens — Multimedia Rehabilitation Assistant

A simple, responsive multimedia web and Python project built for the **12th Exam Advanced Multimedia** assessment.

## Folder Structure
- `index.html`, `style.css`, `app.js` — Interactive responsive web application (Patient & Clinician views, live camera knee tracking with MediaPipe Pose, CSV loader, audio alerts, and accuracy trend chart).
- `data/sample_rehab_data.csv` — Small hand-made sample dataset (12 rows, not real patient data).
- `scripts/analyze_session_data.py` — Clean Python script demonstrating CSV ingestion and joint angle analysis.
- `PROJECT_REPORT.md` — Complete documentation aligned with all 6 exam steps and the 20-mark grading rubric.

## How to Run
1. **Web App:** run `python -m http.server 8000` inside this folder, then open `http://localhost:8000` in Chrome or Edge. Internet is needed to load the pose model.
2. **Python Analysis Script:**
   ```bash
   python scripts/analyze_session_data.py
   python scripts/analyze_session_data.py data/squat_features_augmented.csv
   ```
   The second command analyzes the Kaggle squat dataset offline (see below); the web demo still uses the bundled sample CSV and live camera.
3. **Using Your Own CSV:** Click **"Load CSV data"** inside the web app to load any CSV file containing a knee angle column (e.g. `knee_angle_deg`) and optionally a strain column (e.g. `audio_strain_db`).
   - Loading `data/squat_features_augmented.csv` is detected automatically: the app shows **Video** and **Form class** selectors, filters `right_knee_angle` to one video + one class sorted by frame, and applies a **video-calibrated squat profile** (depth cutoff = midpoint between that video's correct and shallow median bottom angles; labels 0/1 shown as codes 0/10). **Correct Reps** and **Shallow Reps** are counted separately.
   - Auto Play adapts its speed to the sequence length so longer sessions finish in seconds rather than minutes.

## Kaggle Dataset (offline Python analysis)
- **Dataset:** *Squat Exercise Pose Dataset* by Thashmila Dewmini — https://www.kaggle.com/datasets/thashmiladewmini/squat-exercise-pose-dataset
- **File:** `data/squat_features_augmented.csv` (raw, unmodified; 47,442 rows, 15 videos, labels 0–5).
- **License:** Kaggle dataset metadata lists **CC BY-SA 4.0** (the dataset description text says CC BY 4.0) — attribution and share-alike apply.
- **How it is used:** the web app and `scripts/analyze_session_data.py` read `right_knee_angle`, filter labels `0` (Correct squat → reported code **0**) and `1` (Shallow squat → reported code **10**), group by `(video_file, label)` and sort by `frame`; they compute average knee angles per class and use an **auto-calibrated squat profile** for rep detection/validity (prototype rule, not clinically validated).
- The raw file is not modified; in the web app, load it with **Load CSV data**, pick a video and form class, then press **Use selected sequence** → **Auto Play**.

## OpenCV Version (desktop)
```bash
pip install opencv-python mediapipe
python scripts/camera.py
```
The first run downloads the pose model (internet needed). Press **Q** to quit.

## Using the Camera
1. Press **Start Camera** and allow access.
2. Stand **sideways** to the camera with hip, knee and ankle visible.
3. Stand straight, bend the knee to about 90°, then straighten. The rep is scored when you straighten.
