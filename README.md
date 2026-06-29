# Face Detection OpenCV

Face Detection OpenCV is a real-time webcam face detection and recognition project built with Python and OpenCV. It includes a general Haar Cascade face detector and a personalized LBPH recognition workflow.

## Highlights

- Real-time face detection from webcam input.
- Haar Cascade based face localization.
- Styled bounding boxes, timestamp overlay, FPS display, and capture counter.
- Automatic face capture with cooldown.
- Manual screenshot support.
- Optional beep alert when a face appears.
- Face sample collection for a personalized recognition model.
- LBPH-based recognition to distinguish the trained user's face from unknown faces.

## Tech Stack

| Area | Tools |
| --- | --- |
| Language | Python |
| Computer vision | OpenCV |
| Detection | Haar Cascade |
| Recognition | LBPH Face Recognizer |
| Utilities | threading, datetime, local file output |

## Project Structure

```text
face-detection-opencv/
├── face_detection.py      # General real-time face detection
├── collect_faces.py       # Collect user face samples
├── train_and_detect.py    # Train and run personalized recognition
├── my_face_model.yml      # Trained LBPH model
├── captured_faces/        # Saved detection captures
└── my_face_data/          # Training face samples
```

## Getting Started

### Prerequisites

- Python 3.9+
- Webcam access

### Installation

```bash
git clone https://github.com/rs9313399-dot/face-detection-opencv.git
cd face-detection-opencv
python -m venv .venv
.venv\Scripts\activate
pip install opencv-contrib-python numpy
```

For macOS/Linux:

```bash
source .venv/bin/activate
```

## Usage

### Run general face detection

```bash
python face_detection.py
```

### Collect face samples

```bash
python collect_faces.py
```

### Train and run personalized recognition

```bash
python train_and_detect.py
```

## Controls

| Key | Action |
| --- | --- |
| `Q` | Quit |
| `S` | Save a manual screenshot |
| `B` | Toggle beep sound in the detection script |
| `R` | Retrain the recognition model in the recognition script |

## Output

Captured frames are saved in:

```text
captured_faces/
```

Training samples are stored in:

```text
my_face_data/
```

## Privacy Note

This repository currently contains generated face images and a trained model. Treat them as private biometric data when sharing or deploying the project.

## Author

Built by [Ratnesh Singh](https://github.com/rs9313399-dot).

