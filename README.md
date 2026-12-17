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
   ```
3. **Using Your Own CSV:** Click **"Load CSV data"** inside the web app to load any CSV file containing a knee angle column (e.g. `knee_angle_deg`) and optionally a strain column (e.g. `audio_strain_db`).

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
