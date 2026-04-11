"""
╔══════════════════════════════════════════════╗
║   Advanced Real-Time Face Detection System   ║
║   Uses: OpenCV only (no MediaPipe issues!)   ║
╚══════════════════════════════════════════════╝
"""

import cv2
import os
import time
import datetime
import threading

# ─── CONFIGURATION ────────────────────────────────────────────────────────────

SAVE_DIR            = "captured_faces"
COOLDOWN_SECONDS    = 3
BEEP_ENABLED        = True
CAMERA_INDEX        = 0
SCALE_FACTOR        = 1.1
MIN_NEIGHBORS       = 6
MIN_FACE_SIZE       = (60, 60)

# ─── COLORS (BGR) ─────────────────────────────────────────────────────────────

COLOR_BOX     = (0, 255, 120)
COLOR_TEXT    = (255, 255, 255)
COLOR_HUD_BG  = (20, 20, 20)
COLOR_STAMP   = (180, 180, 180)


# ──────────────────────────────────────────────────────────────────────────────
# MODULE 1 — Setup
# ──────────────────────────────────────────────────────────────────────────────

def setup_directories():
    if not os.path.exists(SAVE_DIR):
        os.makedirs(SAVE_DIR)
        print(f"[SETUP] Created save directory: '{SAVE_DIR}'")
    else:
        print(f"[SETUP] Save directory ready: '{SAVE_DIR}'")


def load_cascade():
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(cascade_path)
    if detector.empty():
        print("[ERROR] Could not load face cascade model!")
        exit(1)
    print(f"[SETUP] Haar Cascade loaded OK")
    return detector


def init_camera():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam!")
        exit(1)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[SETUP] Camera opened at {w}x{h}")
    return cap


# ──────────────────────────────────────────────────────────────────────────────
# MODULE 2 — Sound Alert
# ──────────────────────────────────────────────────────────────────────────────

def play_beep():
    def _beep():
        try:
            import winsound
            winsound.Beep(1000, 200)
        except Exception:
            print('\a', end='', flush=True)
    if BEEP_ENABLED:
        threading.Thread(target=_beep, daemon=True).start()


# ──────────────────────────────────────────────────────────────────────────────
# MODULE 3 — Face Detection
# ──────────────────────────────────────────────────────────────────────────────

def detect_faces(gray_frame, detector):
    faces = detector.detectMultiScale(
        gray_frame,
        scaleFactor=SCALE_FACTOR,
        minNeighbors=MIN_NEIGHBORS,
        minSize=MIN_FACE_SIZE,
        flags=cv2.CASCADE_SCALE_IMAGE
    )
    return faces if len(faces) > 0 else []


def draw_face_box(frame, x, y, w, h, face_num):
    x2, y2 = x + w, y + h
    c = COLOR_BOX
    t = 3
    cl = 22

    cv2.rectangle(frame, (x, y), (x2, y2), c, 1)

    cv2.line(frame, (x, y),   (x + cl, y),   c, t)
    cv2.line(frame, (x, y),   (x, y + cl),   c, t)
    cv2.line(frame, (x2, y),  (x2 - cl, y),  c, t)
    cv2.line(frame, (x2, y),  (x2, y + cl),  c, t)
    cv2.line(frame, (x, y2),  (x + cl, y2),  c, t)
    cv2.line(frame, (x, y2),  (x, y2 - cl),  c, t)
    cv2.line(frame, (x2, y2), (x2 - cl, y2), c, t)
    cv2.line(frame, (x2, y2), (x2, y2 - cl), c, t)

    label = f"FACE #{face_num}"
    label_y = y - 10 if y - 10 > 15 else y + 20
    (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    cv2.rectangle(frame, (x, label_y - lh - 4), (x + lw + 6, label_y + 2), c, -1)
    cv2.putText(frame, label, (x + 3, label_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)


# ──────────────────────────────────────────────────────────────────────────────
# MODULE 4 — HUD & Timestamp
# ──────────────────────────────────────────────────────────────────────────────

def draw_hud(frame, fps, face_count, captures):
    lines = [
        f"FPS      : {fps:.1f}",
        f"Faces    : {face_count}",
        f"Captures : {captures}",
    ]
    x, y0 = 10, 10
    lh, pad, bw = 22, 8, 195
    bh = lh * len(lines) + pad * 2
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y0), (x + bw, y0 + bh), COLOR_HUD_BG, -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    for i, line in enumerate(lines):
        cv2.putText(frame, line,
                    (x + pad, y0 + pad + (i + 1) * lh - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_TEXT, 1, cv2.LINE_AA)


def draw_timestamp(frame):
    h, w = frame.shape[:2]
    ts = datetime.datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
    (tw, _), _ = cv2.getTextSize(ts, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.putText(frame, ts, (w - tw - 10, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_STAMP, 1, cv2.LINE_AA)


# ──────────────────────────────────────────────────────────────────────────────
# MODULE 5 — Auto Capture
# ──────────────────────────────────────────────────────────────────────────────

def save_capture(frame, count):
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(SAVE_DIR, f"face_{ts}_{count:04d}.jpg")
    cv2.imwrite(path, frame)
    print(f"[CAPTURE] Saved -> {path}")
    return count + 1


# ──────────────────────────────────────────────────────────────────────────────
# MODULE 6 — FPS Counter
# ──────────────────────────────────────────────────────────────────────────────

class FPSCounter:
    def __init__(self, window=30):
        self.times = []
        self.window = window

    def tick(self):
        self.times.append(time.time())
        if len(self.times) > self.window:
            self.times.pop(0)

    def fps(self):
        if len(self.times) < 2:
            return 0.0
        elapsed = self.times[-1] - self.times[0]
        return (len(self.times) - 1) / elapsed if elapsed > 0 else 0.0


# ──────────────────────────────────────────────────────────────────────────────
# MODULE 7 — Main Loop
# ──────────────────────────────────────────────────────────────────────────────

def run():
    print("=" * 54)
    print("   Face Detection System   ")
    print("=" * 54)
    print("[INFO] Q = Quit | S = Save screenshot | B = Toggle beep")
    print("=" * 54)

    setup_directories()
    detector   = load_cascade()
    cap        = init_camera()
    fps_ctr    = FPSCounter()

    beep_on          = BEEP_ENABLED
    last_capture     = 0
    capture_count    = 0
    face_was_present = False

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[ERROR] Frame read failed!")
                break

            fps_ctr.tick()
            frame   = cv2.flip(frame, 1)
            h, w    = frame.shape[:2]

            gray    = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray    = cv2.equalizeHist(gray)

            faces   = detect_faces(gray, detector)
            count   = len(faces)
            now     = time.time()

            for i, (fx, fy, fw, fh) in enumerate(faces):
                draw_face_box(frame, fx, fy, fw, fh, i + 1)

            if count > 0:
                if not face_was_present and beep_on:
                    play_beep()
                    print(f"[ALERT] Face detected! ({count} face(s))")
                face_was_present = True

                if now - last_capture >= COOLDOWN_SECONDS:
                    capture_count = save_capture(frame, capture_count)
                    last_capture  = now
            else:
                if face_was_present:
                    print("[INFO] Face left the frame.")
                face_was_present = False

            draw_hud(frame, fps_ctr.fps(), count, capture_count)
            draw_timestamp(frame)

            beep_status = "ON" if beep_on else "OFF"
            status = f"BEEP:{beep_status}  |  Q=Quit  S=Save  B=Toggle Beep"
            cv2.putText(frame, status, (10, h - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (130, 130, 130), 1, cv2.LINE_AA)

            cv2.imshow("Face Detection System", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("[INFO] Quitting...")
                break
            elif key == ord('s'):
                capture_count = save_capture(frame, capture_count)
            elif key == ord('b'):
                beep_on = not beep_on
                print(f"[INFO] Beep {'ON' if beep_on else 'OFF'}")

    finally:
        cap.release()
        cv2.destroyAllWindows()
        print(f"\n[DONE] Session ended. Total captures: {capture_count}")
        print(f"[DONE] Saved in: ./{SAVE_DIR}/")


if __name__ == "__main__":
    run()