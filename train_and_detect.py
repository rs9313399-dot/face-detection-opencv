"""
Step 2 — Train + Detect: Sirf TERA chehra detect karega!
"""

import cv2
import os
import numpy as np
import time
import datetime
import threading

# ─── CONFIG ───────────────────────────────────────────────────────────────────
DATA_DIR         = "my_face_data"
MODEL_FILE       = "my_face_model.yml"
SAVE_DIR         = "captured_faces"
CONFIDENCE_LIMIT = 70     # Lower = stricter match. 70 is good sweet spot.
COOLDOWN_SECONDS = 3
CAMERA_INDEX     = 0

# ─── COLORS ───────────────────────────────────────────────────────────────────
GREEN  = (0, 255, 120)
RED    = (0, 60, 255)
WHITE  = (255, 255, 255)
GRAY   = (150, 150, 150)

# ──────────────────────────────────────────────────────────────────────────────

def play_beep():
    def _b():
        try:
            import winsound
            winsound.Beep(1000, 200)
        except:
            print('\a', end='', flush=True)
    threading.Thread(target=_b, daemon=True).start()


def train_model():
    """
    LBPH (Local Binary Pattern Histogram) model ko train karo.
    Ye tera face pattern memorize kar leta hai.
    """
    print("[TRAIN] Training model on your face data...")
    faces, labels = [], []

    for filename in os.listdir(DATA_DIR):
        if filename.endswith(".jpg"):
            path = os.path.join(DATA_DIR, filename)
            img  = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                faces.append(img)
                labels.append(0)   # 0 = "you"

    if len(faces) == 0:
        print("[ERROR] Koi face data nahi mila! Pehle collect_faces.py run karo.")
        exit(1)

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(faces, np.array(labels))
    recognizer.save(MODEL_FILE)
    print(f"[TRAIN] Model trained on {len(faces)} photos! Saved as '{MODEL_FILE}'")
    return recognizer


def load_model():
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(MODEL_FILE)
    print(f"[SETUP] Model loaded from '{MODEL_FILE}'")
    return recognizer


def draw_hud(frame, fps, detected, captures):
    lines = [f"FPS: {fps:.1f}", f"My Face: {'YES!' if detected else 'no'}", f"Saves: {captures}"]
    overlay = frame.copy()
    cv2.rectangle(overlay, (8,8), (180, 82), (20,20,20), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    for i, l in enumerate(lines):
        color = GREEN if (i==1 and detected) else WHITE
        cv2.putText(frame, l, (14, 30 + i*22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1, cv2.LINE_AA)


def save_capture(frame, count):
    os.makedirs(SAVE_DIR, exist_ok=True)
    ts   = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(SAVE_DIR, f"me_{ts}_{count:04d}.jpg")
    cv2.imwrite(path, frame)
    print(f"[CAPTURE] Saved -> {path}")
    return count + 1


def run():
    print("="*54)
    print("  My Face Only — Detection System")
    print("="*54)

    # Train karo agar model nahi hai
    if os.path.exists(MODEL_FILE):
        print(f"[INFO] Model already exists. Loading...")
        recognizer = load_model()
    else:
        recognizer = train_model()

    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector     = cv2.CascadeClassifier(cascade_path)
    cap          = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    last_save        = 0
    capture_count    = 0
    was_detected     = False
    prev_time        = time.time()

    print("[INFO] Q=Quit | S=Save | R=Retrain model")
    print("[INFO] Sirf tera chehra green box dikhayega!")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w  = frame.shape[:2]
        now   = time.time()
        fps   = 1.0 / (now - prev_time + 1e-9)
        prev_time = now

        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray  = cv2.equalizeHist(gray)

        faces = detector.detectMultiScale(gray, 1.1, 6, minSize=(60,60))

        my_face_detected = False

        for (x, y, fw, fh) in faces:
            face_crop  = gray[y:y+fh, x:x+fw]
            face_crop  = cv2.resize(face_crop, (200, 200))

            label, confidence = recognizer.predict(face_crop)

            is_me = (label == 0 and confidence < CONFIDENCE_LIMIT)

            if is_me:
                # GREEN box = tera chehra!
                my_face_detected = True
                color = GREEN
                text  = f"ME  ({int(confidence)})"
            else:
                # RED box = koi aur
                color = RED
                text  = f"UNKNOWN ({int(confidence)})"

            # Draw box
            cv2.rectangle(frame, (x,y), (x+fw, y+fh), color, 2)
            cv2.line(frame, (x,y), (x+18,y), color, 3)
            cv2.line(frame, (x,y), (x,y+18), color, 3)
            cv2.line(frame, (x+fw,y), (x+fw-18,y), color, 3)
            cv2.line(frame, (x+fw,y), (x+fw,y+18), color, 3)
            cv2.line(frame, (x,y+fh), (x+18,y+fh), color, 3)
            cv2.line(frame, (x,y+fh), (x,y+fh-18), color, 3)
            cv2.line(frame, (x+fw,y+fh), (x+fw-18,y+fh), color, 3)
            cv2.line(frame, (x+fw,y+fh), (x+fw,y+fh-18), color, 3)

            lbl_y = y-10 if y>20 else y+20
            (lw,lh),_ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(frame, (x, lbl_y-lh-3), (x+lw+6, lbl_y+2), color, -1)
            cv2.putText(frame, text, (x+3, lbl_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,0,0), 1, cv2.LINE_AA)

        # Beep + auto-save on MY face
        if my_face_detected:
            if not was_detected:
                play_beep()
                print("[ALERT] Tera chehra mil gaya!")
            was_detected = True
            if now - last_save >= COOLDOWN_SECONDS:
                capture_count = save_capture(frame, capture_count)
                last_save = now
        else:
            if was_detected:
                print("[INFO] Face frame se bahar gaya.")
            was_detected = False

        # Timestamp bottom-right
        ts = datetime.datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
        (tw,_),_ = cv2.getTextSize(ts, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.putText(frame, ts, (w-tw-10, h-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, GRAY, 1, cv2.LINE_AA)

        draw_hud(frame, fps, my_face_detected, capture_count)

        status = "Q=Quit  S=Save  R=Retrain"
        cv2.putText(frame, status, (10, h-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, GRAY, 1, cv2.LINE_AA)

        cv2.imshow("My Face Detection", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            capture_count = save_capture(frame, capture_count)
        elif key == ord('r'):
            print("[INFO] Retraining model...")
            recognizer = train_model()

    cap.release()
    cv2.destroyAllWindows()
    print(f"\n[DONE] Total captures: {capture_count}")


if __name__ == "__main__":
    run()
