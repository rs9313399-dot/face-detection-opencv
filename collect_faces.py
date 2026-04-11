"""
Step 1 — Apna face capture karo (sirf ek baar karna hai)
50 photos lega automatically, phir band ho jayega.
"""

import cv2
import os

SAVE_DIR    = "my_face_data"
SAMPLES     = 200        # Kitne photos chahiye
CAMERA_INDEX = 0

os.makedirs(SAVE_DIR, exist_ok=True)

cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
detector     = cv2.CascadeClassifier(cascade_path)
cap          = cv2.VideoCapture(CAMERA_INDEX)

print("="*50)
print("  FACE COLLECTION — Apna chehra camera ke saamne rakho!")
print("  Thoda hilao, muskurao, alag angles try karo")
print("  Q dabao band karne ke liye")
print("="*50)

count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray  = cv2.equalizeHist(gray)

    faces = detector.detectMultiScale(gray, 1.1, 6, minSize=(60,60))

    for (x, y, w, h) in faces:
        count += 1
        # Sirf face crop karke save karo
        face_crop = gray[y:y+h, x:x+w]
        face_crop = cv2.resize(face_crop, (200, 200))
        filename  = os.path.join(SAVE_DIR, f"face_{count:04d}.jpg")
        cv2.imwrite(filename, face_crop)

        # Box + counter on screen
        cv2.rectangle(frame, (x,y), (x+w, y+h), (0,255,120), 2)
        cv2.putText(frame, f"Captured: {count}/{SAMPLES}",
                    (x, y-10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0,255,120), 2)

    cv2.putText(frame, f"Photos: {count}/{SAMPLES}  |  Q=Quit",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

    cv2.imshow("Face Collection — Apna Chehra Dikhao!", frame)

    if cv2.waitKey(1) & 0xFF == ord('q') or count >= SAMPLES:
        break

cap.release()
cv2.destroyAllWindows()
print(f"\n[DONE] {count} photos save ho gaye '{SAVE_DIR}/' mein!")
print("[NEXT] Ab 'python train_and_detect.py' run karo!")