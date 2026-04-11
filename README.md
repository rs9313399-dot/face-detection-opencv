🎯 Real-Time Face Detection System

A real-time face detection system built with Python and OpenCV using Haar Cascade classifier.

✨ Features



🎥 Real-time face detection via webcam

🟢 Fancy corner-style bounding boxes

📸 Auto-capture images when face is detected (with cooldown)

🔔 Sound alert when a new face appears

🕐 Live timestamp on screen

📊 HUD showing FPS, face count, and total captures

⌨️ Keyboard controls



🖥️ Demo



Camera opens → face detected → green box appears → auto-saved to captured\_faces/ folder



🛠️ Tech Stack

ToolPurposePython 3.xCore languageOpenCVCamera feed, detection, drawingHaar CascadeFace detection modelthreadingNon-blocking beep sound

📦 Installation

bashgit clone https://github.com/rs9313399-dot/face-detection-opencv.git

cd face-detection-opencv

pip install opencv-python

python face\_detection.py

⌨️ Controls

KeyActionQQuitSManual screenshotBToggle beep sound

📁 Output

Captured images are saved in captured\_faces/ folder with timestamped filenames like:

face\_20260411\_153045\_0001.jpg

👨‍💻 Author

rs9313399-dot — B.Tech CS Student

