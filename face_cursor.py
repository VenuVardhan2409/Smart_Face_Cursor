import cv2
import mediapipe as mp
import pyautogui
import time
import numpy as np

# =========================
# Screen & safety
# =========================
screen_w, screen_h = pyautogui.size()
pyautogui.FAILSAFE = False

# =========================
# MediaPipe Face Mesh
# =========================
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

# =========================
# Eye landmark indices
# =========================
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

# =========================
# Blink settings
# =========================
BLINK_THRESHOLD = 0.18
HOLD_TIME = 3  # seconds

left_blink_start = None
right_blink_start = None

# =========================
# Camera
# =========================
cap = cv2.VideoCapture(0)

def eye_ratio(eye):
    v = np.linalg.norm(eye[1] - eye[5])
    h = np.linalg.norm(eye[0] - eye[3])
    return v / h

print("Smart Face Cursor Started")
print("Move head → move cursor")
print("Close LEFT eye 3s → LEFT click")
print("Close RIGHT eye 3s → RIGHT click")
print("Press Q to exit")

# =========================
# Main loop
# =========================
while True:
    ret, frame = cap.read()
    if not ret:
        continue

    # Mirror view for user comfort
    frame = cv2.flip(frame, 1)

    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    if results.multi_face_landmarks:
        lm = results.multi_face_landmarks[0].landmark

        # Nose controls cursor
        nose = lm[1]
        x = int(nose.x * w)
        y = int(nose.y * h)

        # FIXED left-right mapping (Option 1)
        screen_x = np.interp(x, (0, w), (screen_w, 0))
        screen_y = np.interp(y, (0, h), (0, screen_h))
        pyautogui.moveTo(screen_x, screen_y, duration=0.1)

        # Eye landmarks
        left_eye = np.array([(lm[i].x * w, lm[i].y * h) for i in LEFT_EYE])
        right_eye = np.array([(lm[i].x * w, lm[i].y * h) for i in RIGHT_EYE])

        lr = eye_ratio(left_eye)
        rr = eye_ratio(right_eye)
        now = time.time()

        # Left click
        if lr < BLINK_THRESHOLD:
            if left_blink_start is None:
                left_blink_start = now
            elif now - left_blink_start >= HOLD_TIME:
                pyautogui.click()
                print("LEFT CLICK")
                left_blink_start = None
        else:
            left_blink_start = None

        # Right click
        if rr < BLINK_THRESHOLD:
            if right_blink_start is None:
                right_blink_start = now
            elif now - right_blink_start >= HOLD_TIME:
                pyautogui.rightClick()
                print("RIGHT CLICK")
                right_blink_start = None
        else:
            right_blink_start = None

    cv2.imshow("Smart Face Cursor", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
