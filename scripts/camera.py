"""Live knee analysis with OpenCV (video) + MediaPipe (joints). Press Q to quit."""
import os
import sys
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from analyze_session_data import calculate_joint_angle

MODEL = os.path.join(os.path.dirname(__file__), "pose_landmarker_lite.task")
URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
       "pose_landmarker_lite/float16/1/pose_landmarker_lite.task")
if not os.path.exists(MODEL):
    urllib.request.urlretrieve(URL, MODEL)

detector = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=MODEL)))
camera = cv2.VideoCapture(sys.argv[1] if len(sys.argv) > 1 else 0)
reps, lowest, message = 0, None, "Stand sideways, then bend your knee"

while True:
    ok, frame = camera.read()
    if not ok:
        break
    h, w = frame.shape[:2]
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    poses = detector.detect(image).pose_landmarks

    # Hip, knee, ankle of the clearer leg
    leg = max(([poses[0][i] for i in ids] for ids in ((23, 25, 27), (24, 26, 28))),
              key=lambda pts: min(p.visibility for p in pts)) if poses else None

    if leg and min(p.visibility for p in leg) > 0.5:
        hip, knee, ankle = [(int(p.x * w), int(p.y * h)) for p in leg]
        angle = calculate_joint_angle(hip, knee, ankle)
        cv2.line(frame, hip, knee, (0, 255, 0), 4)
        cv2.line(frame, knee, ankle, (0, 255, 0), 4)
        for point in (hip, knee, ankle):
            cv2.circle(frame, point, 8, (255, 180, 0), -1)
        cv2.putText(frame, f"{angle:.0f} deg", (knee[0] + 15, knee[1]), 0, 0.9, (255, 255, 255), 2)

        # One rep = bend below 140, then straighten above 160
        if angle < 140:
            lowest = angle if lowest is None else min(lowest, angle)
        elif angle > 160 and lowest is not None:
            if 80 <= lowest <= 105:
                reps, message = reps + 1, "Valid rep"
            elif lowest < 75:
                message = "Risk: too deep"
            else:
                message = f"Not counted: {lowest:.0f} deg"
            lowest = None
    else:
        cv2.putText(frame, "Show hip, knee and ankle", (10, h - 20), 0, 0.8, (0, 165, 255), 2)

    cv2.putText(frame, f"Reps: {reps}  {message}", (10, 30), 0, 0.7, (0, 255, 255), 2)
    cv2.imshow("OrthoLens", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

detector.close()
camera.release()
cv2.destroyAllWindows()
