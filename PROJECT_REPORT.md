# OrthoLens — At-Home Physical Therapy & Movement Form Assistant
## Comprehensive Project & Rubric Report

---

## 1. Problem Statement
At-home physical therapy patients perform exercises without supervision, and many do not follow their programme: a systematic review reports that non-adherence to home-based physical therapy can reach 70% (Essery et al., 2017, *Disability and Rehabilitation*, 39(6), 519-534, doi:10.3109/09638288.2016.1153160). The specific gap addressed here: during a home knee exercise, the patient cannot tell whether the bend was deep enough or too deep, and the physiotherapist has no objective record of it.

---

## 2. Target Audience
- **Primary Users (Patients):** Individuals undergoing at-home physical rehabilitation (e.g., knee, hip, or lower-body recovery) who need clear, non-overwhelming visual and audio guidance during exercise sessions.
- **Secondary Users (Clinicians / Physiotherapists):** Rehabilitation specialists who review objective session summaries, repetition accuracy, and fatigue/risk flags to adjust care plans remotely.

---

## 3. Multimedia Tools & Application Architecture
### Multimodal Integration
1. **Computer Vision / Video Stream:** Live camera input (`getUserMedia`) paired with an interactive skeletal pose overlay (`HTML5 Canvas`) showing real-time joint angles and color-coded alignment.
2. **Audio Feedback & Strain Monitoring:** Web Audio API real-time acoustic cues (distinct confirmation vs. warning tones). Strain levels are read from the simulated `audio_strain_db` dataset column (the microphone is not used; live microphone analysis is future work).
3. **Interactive Dual-Role UI:** Responsive web interface adaptable to desktop and mobile browsers, separating the uncluttered **Patient Rehab Session** view from the **Clinician Summary** view.

### End-to-End Application Workflow
```text
[Input: Live Camera / Sample CSV Dataset]
                  │
                  ▼
[Preprocessing & Privacy Layer: Local Consent Check + Angle/Signal Normalization]
                  │
                  ▼
[Analytical Engine: Joint Angle Calculation, Rep Detection & Fatigue/Risk Scoring]
                  │
                  ▼
[Visualization & Feedback: Color-Coded Skeletal Overlay, Audio Cues & Accuracy Trend Chart]
                  │
                  ▼
[Actionable Outcomes: Real-Time Form Alerts, Adaptive Target Reduction & Clinician Escalation]
```

---

## 4. Data Collection & Ethics
### Data Sources & Modalities
- **Live video:** webcam frames, from which hip, knee and ankle landmarks are extracted.
- **Sample dataset:** `data/sample_rehab_data.csv`, a small hand-made (synthetic) file of 12 rows in a tabular layout (knee, hip and shoulder angles, `audio_strain_db`, label). It is used to demonstrate and check the rules, not to train a model. The app reads the knee angle and strain columns.
- **Public datasets for future work (not used by the code; e.g. on Kaggle):** `sulaimanmuhammed/wlu-rehabilitation-posture` and `muhannadtuameh/exercise-recognition`.
- **Kaggle Squat Exercise Pose Dataset:** `data/squat_features_augmented.csv` from *Squat Exercise Pose Dataset* by Thashmila Dewmini (https://www.kaggle.com/datasets/thashmiladewmini/squat-exercise-pose-dataset). Kaggle metadata lists **CC BY-SA 4.0** (description text says CC BY 4.0). It contains 47,442 per-frame rows across 15 videos and six form labels. The app and offline script use `right_knee_angle` and labels 0 (Correct → code 0) and 1 (Shallow → code 10), grouped per video/label and sorted by frame; they report average angles per class (overall 73.3°, correct 64.56°, shallow 82.05°). Correct squats are pose keypoints from YouTube videos via MediaPipe; other form errors are synthetically perturbed. Because the dataset's squat angle convention differs from the mini-squat rehab thresholds (class means: correct 64.56°, shallow 82.05°), loading it in the web app opens Video/Form selectors and applies a separate **video-calibrated squat profile**: p90 standing baseline for rep detection, and depth cutoff at the midpoint between that video's correct and shallow median bottom angles (e.g., 28° for co10). Correct and shallow reps are counted separately. The rehab profile stays unchanged for the sample CSV and live camera. Prototype thresholds are not clinically validated.

### Collection Methodology, Privacy & Ethics
- **Explicit User Consent:** The consent box is unchecked by default and must be ticked before processing movement frames or sensor rows.
- **Privacy-by-Design (Local-First Processing):** Video frames and CSV readings are processed locally in the browser/device; raw video streams are never transmitted or stored externally, and session metrics stay in the browser until the user downloads the report.

---

## 5. Data Analysis
### Analytical Pipeline
1. **Pose estimation:** MediaPipe returns landmarks; the leg with the higher visibility (above 0.5) is used.
2. **Preprocessing (camera):** landmarks are converted to pixel coordinates and the angle is smoothed: `s = 0.6 * previous + 0.4 * new`.
3. **Feature extraction:** the knee angle is the angle between the knee-to-hip and knee-to-ankle vectors.
4. **Rep detection:** an attempt starts when the angle drops below 140° and ends when it rises above 160°. It is scored by the lowest angle reached.
5. **Classification:** valid if the lowest angle is 80°-105°; risk if below 75° or (CSV only) strain above 52 dB; otherwise not counted.
6. **Accuracy score:** `max(45, 100 - 0.65 * |lowest angle - 90|)`, averaged over attempts.

These thresholds are design choices for the prototype and have not been clinically validated.

### Tools & Frameworks
- **MediaPipe Pose Landmarker (JavaScript):** Detects hip, knee and ankle landmarks from the live camera, in the browser.
- **OpenCV (Python, `scripts/camera.py`):** Desktop camera version: captures frames and draws the knee overlay, angle and rep count, with MediaPipe detecting the joints.
- **HTML5 Canvas & Web Audio API:** Skeleton overlay, accuracy chart and audio cues.
- **Python (`scripts/analyze_session_data.py`):** Offline CSV ingestion and session KPI aggregation.

---

## 6. Data Visualization & User-Centric Feedback
- **Real-Time Skeletal Overlay:** Renders hip, knee, and ankle segments directly over the stage with dynamic color encoding (green for safe form, amber for corrective alerts) and live degree readouts.
- **Session Accuracy Trend Chart:** Line and point chart with labelled axes tracking repetition accuracy across the session so users and clinicians can spot fatigue drop-offs immediately.
- **Role-Separated UX:** Patients see concise, large-font numbers and single-sentence prompts to avoid cognitive overload while exercising, whereas clinicians see aggregated risk counts and structured clinical notes.

---

## 7. Actionable Outcomes
1. **Real-Time Corrective Alerts:** Immediate visual and audio prompts guide the user to adjust depth or slow down when joint angles leave the safe range.
2. **Adaptive Care Adjustments:** When risk or fatigue alerts trigger, the system automatically reduces the session's target repetition count to prevent overexertion.
3. **Clinician Escalation:** The user downloads a session report (attempts, valid reps, risk alerts, accuracy per rep, recommendation) and shares it with the physiotherapist.

---

## 8. Limitations & Future Work
- The 12-row sample file is synthetic and only demonstrates the rules; no model is trained and no clinical claims are made.
- Angle thresholds (80°-105° valid, below 75° risk, 52 dB strain) are prototype design choices and are not clinically validated; a physiotherapist should set them per patient.
- The strain signal comes from a dataset column, not a live microphone.
- Future work: train on a public rehabilitation dataset, add live audio analysis, support more exercises and validate thresholds with clinicians.

## 9. Presentation & Demo Plan (about 5 minutes)
1. Problem and audience (slide 2): one sentence on the adherence gap and who benefits.
2. Architecture (slide 3): walk the input-to-output flow.
3. Live demo: tick consent, press **Start Camera**, stand sideways, do one valid rep and one too-shallow rep, then switch to **Clinician Report** and download the report.
4. Backup if the camera or internet fails: tick consent, press **Auto Play** to replay the sample data and show the same chart, alerts and report.
5. Close with limitations and future work (slides 4-7 cover data, analysis, visualization and outcomes).
