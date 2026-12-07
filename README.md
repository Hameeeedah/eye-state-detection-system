# Eye State Detection Using Computer Vision

A real-time eye-state classification project using YOLO, MediaPipe and OpenCV.

## Project Overview

This project explores the use of computer vision and deep learning to recognise different eye states through a webcam.

A trained YOLO classification model identifies three categories:

- Open
- Closed
- Partially Closed

The system combines MediaPipe facial landmark detection with YOLO-based image classification to locate and classify the eyes in a live camera feed.

## Project Objectives

- Develop a deep learning model for eye-state classification.
- Apply facial landmark detection to locate the eyes.
- Extract eye regions from live webcam frames.
- Integrate a trained classification model with OpenCV.
- Explore the potential use of eye-state monitoring in drowsiness-related applications.

## Technologies Used

| Technology | Application |
|---|---|
| Python | Main programming language |
| YOLO (Ultralytics) | Eye-state classification |
| MediaPipe | Facial landmark detection |
| OpenCV | Webcam access and image processing |
| Google Colab | Model training |
| Git and GitHub | Version control and documentation |

## How It Works

1. OpenCV captures live video from the webcam.
2. MediaPipe detects facial landmarks.
3. Selected landmarks are used to locate both eyes.
4. The eye regions are extracted from the video frame.
5. The trained YOLO model classifies each eye.
6. The predicted eye state and confidence score are displayed on the webcam feed.

## Dataset

The project uses the [Eye Blink Detection dataset](https://github.com/hamzahsaleem/eye-blink-detection).

The dataset contains 300 images across three categories:

| Category | Training Images | Validation Images |
|---|---:|---:|
| Open | 80 | 20 |
| Closed | 80 | 20 |
| Partially Closed | 80 | 20 |
| **Total** | **240** | **60** |

## Model Training

A pretrained YOLO26n classification model was fine-tuned using Google Colab.

Training configuration:

- Epochs: 15
- Image size: 224 × 224
- Batch size: 16
- Random seed: 42

The trained model is saved as `models/best.pt`.

## Repository Structure

```text
eye-state-detection/
├── models/
├── notebooks/
├── screenshots/
├── docs/
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

Clone the repository:

```bash
git clone YOUR_REPOSITORY_URL
cd eye-state-detection
```

Create a virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
python main.py
```

Press `q` to close the webcam window.

## Current Limitations

- The training dataset is relatively small.
- Predictions may fluctuate between frames.
- Lighting, camera angle and eye-region cropping can affect classification.
- The model has not been extensively evaluated across different users and environments.

This implementation performs eye-state classification; it is not yet a validated drowsiness detection system.

## Future Improvements

- Expand the dataset with more diverse images.
- Improve eye-region extraction.
- Evaluate classification performance using appropriate metrics.
- Introduce temporal analysis to reduce prediction fluctuations.
- Explore a more complete drowsiness-monitoring system.

## Project Status

**Initial prototype completed.** Further improvement and evaluation are required.

## Acknowledgements

- [Ultralytics](https://docs.ultralytics.com/)
- [MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker)
- [Eye Blink Detection Dataset](https://github.com/hamzahsaleem/eye-blink-detection)