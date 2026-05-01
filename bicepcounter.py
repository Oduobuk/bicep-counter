import cv2
import mediapipe as mp
import numpy as np
import os
from datetime import datetime

# Initialize MediaPipe
mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose

# Calculate angle between 3 points
def calculate_angle(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)
    
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians*180.0/np.pi)
    if angle > 180.0:
        angle = 360 - angle
    return angle

# Camera initialization
def get_camera():
    for index in [0, 1]:
        cap = cv2.VideoCapture(index)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                return cap
            cap.release()
    return None

cap = get_camera()

if cap is None:
    print("Error: Could not access camera.")
    exit()

# Counters and Stages
l_counter = 0
r_counter = 0
l_stage = None
r_stage = None

# Visibility Threshold (0.0 to 1.0)
# Only process if MediaPipe is at least 60% confident it sees the landmark
VIS_THRESHOLD = 0.6

# Form Feedback
l_feedback = "Waiting for Arm..."
r_feedback = "Waiting for Arm..."

print("Pro Dual-Arm Tracker Started. Step back so your torso is visible!")

with mp_pose.Pose(
    min_detection_confidence=0.5, 
    min_tracking_confidence=0.5,
    model_complexity=1
) as pose:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            continue

        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False
        results = pose.process(image)
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        
        h, w, _ = image.shape

        try:
            if results.pose_landmarks:
                landmarks = results.pose_landmarks.landmark
                
                # --- LEFT ARM LOGIC ---
                l_sh_lm = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value]
                l_el_lm = landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value]
                l_wr_lm = landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value]

                # Only track if confidence is high (avoids tracking face)
                if all(lm.visibility > VIS_THRESHOLD for lm in [l_sh_lm, l_el_lm, l_wr_lm]):
                    l_shoulder = [l_sh_lm.x, l_sh_lm.y]
                    l_elbow = [l_el_lm.x, l_el_lm.y]
                    l_wrist = [l_wr_lm.x, l_wr_lm.y]

                    l_angle = calculate_angle(l_shoulder, l_elbow, l_wrist)
                    cv2.putText(image, f"L: {int(l_angle)}", (int(l_elbow[0]*w), int(l_elbow[1]*h)), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

                    if abs(l_elbow[0] - l_shoulder[0]) > 0.08:
                        l_feedback = "L: Elbow Forward!"
                    else:
                        l_feedback = "L: Good"

                    if l_angle > 150: l_stage = "down"
                    if l_angle < 40 and l_stage == 'down':
                        l_stage = "up"
                        l_counter += 1
                        os.system(f'say "Left {l_counter}" &')
                else:
                    l_feedback = "L: Not Visible"

                # --- RIGHT ARM LOGIC ---
                r_sh_lm = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value]
                r_el_lm = landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value]
                r_wr_lm = landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value]

                if all(lm.visibility > VIS_THRESHOLD for lm in [r_sh_lm, r_el_lm, r_wr_lm]):
                    r_shoulder = [r_sh_lm.x, r_sh_lm.y]
                    r_elbow = [r_el_lm.x, r_el_lm.y]
                    r_wrist = [r_wr_lm.x, r_wr_lm.y]

                    r_angle = calculate_angle(r_shoulder, r_elbow, r_wrist)
                    cv2.putText(image, f"R: {int(r_angle)}", (int(r_elbow[0]*w), int(r_elbow[1]*h)), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

                    if abs(r_elbow[0] - r_shoulder[0]) > 0.08:
                        r_feedback = "R: Elbow Forward!"
                    else:
                        r_feedback = "R: Good"

                    if r_angle > 150: r_stage = "down"
                    if r_angle < 40 and r_stage == 'down':
                        r_stage = "up"
                        r_counter += 1
                        os.system(f'say "Right {r_counter}" &')
                else:
                    r_feedback = "R: Not Visible"

        except Exception as e:
            pass

        # --- UI OVERLAY ---
        cv2.rectangle(image, (0,0), (w, 110), (30, 30, 30), -1)
        
        # LEFT Section
        cv2.rectangle(image, (5, 5), (int(w/2)-5, 105), (245, 117, 16), 2)
        cv2.putText(image, 'LEFT ARM', (15,25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1, cv2.LINE_AA)
        cv2.putText(image, str(l_counter), (20,75), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255,255,255), 2, cv2.LINE_AA)
        cv2.putText(image, l_feedback, (15,95), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,0,255) if "!" in l_feedback else (0,255,0), 1, cv2.LINE_AA)
        
        # RIGHT Section
        cv2.rectangle(image, (int(w/2)+5, 5), (w-5, 105), (245, 66, 230), 2)
        cv2.putText(image, 'RIGHT ARM', (int(w/2)+15,25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1, cv2.LINE_AA)
        cv2.putText(image, str(r_counter), (int(w/2)+20,75), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255,255,255), 2, cv2.LINE_AA)
        cv2.putText(image, r_feedback, (int(w/2)+15,95), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,0,255) if "!" in r_feedback else (0,255,0), 1, cv2.LINE_AA)

        if results.pose_landmarks:
            mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                                      mp_drawing.DrawingSpec(color=(245,117,66), thickness=2, circle_radius=2),
                                      mp_drawing.DrawingSpec(color=(245,66,230), thickness=2, circle_radius=2))

        cv2.imshow('Separable Dual-Arm Counter', image)
        if cv2.waitKey(10) & 0xFF == ord('q'): break

# Final Log
timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
log_entry = f"{timestamp} | WORKOUT COMPLETED | Left: {l_counter} reps | Right: {r_counter} reps\n"

with open("workout_log.txt", "a") as f:
    f.write(log_entry)

cap.release()
cv2.destroyAllWindows()
