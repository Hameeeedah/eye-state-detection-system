
import time
import cv2
import mediapipe as mp
from ultralytics import YOLO

# 1. Load the trained YOLO model
model = YOLO("models/best.pt")

# 2. Define eye landmark indices
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]

# 3. Configure MediaPipe
BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = FaceLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="models/face_landmarker.task"
    ),
    running_mode=VisionRunningMode.VIDEO,
    num_faces=1
)

# 4. Start facial landmark detection
with FaceLandmarker.create_from_options(options) as landmarker:

    camera = cv2.VideoCapture(0)
    last_timestamp_ms = 0

    while camera.isOpened():

        success, frame = camera.read()

        if not success:
            print("Could not access camera.")
            break

        height, width, _ = frame.shape

        # Convert frame from BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        # Ensure monotonically increasing timestamp for MediaPipe
        timestamp_ms = int(time.time() * 1000)
        if timestamp_ms <= last_timestamp_ms:
            timestamp_ms = last_timestamp_ms + 1
        last_timestamp_ms = timestamp_ms

        results = landmarker.detect_for_video(
            mp_image, timestamp_ms
        )

        # 5. Process detected face
        if results.face_landmarks:

            for face_landmarks in results.face_landmarks:

                for eye_name, eye_indices in [
                    ("Left Eye", LEFT_EYE),
                    ("Right Eye", RIGHT_EYE)
                ]:

                    points = []

                    for index in eye_indices:
                        landmark = face_landmarks[index]

                        x = int(landmark.x * width)
                        y = int(landmark.y * height)

                        points.append((x, y))

                    x_values = [p[0] for p in points]
                    y_values = [p[1] for p in points]

                    padding = 15

                    x_min = max(0, min(x_values) - padding)
                    y_min = max(0, min(y_values) - padding)
                    x_max = min(width, max(x_values) + padding)
                    y_max = min(height, max(y_values) + padding)

                    # 6. Extract eye image
                    eye_crop = frame[y_min:y_max, x_min:x_max]

                    if eye_crop.size == 0:
                        continue

                    # 7. Predict eye state using YOLO
                    prediction = model.predict(
                        eye_crop,
                        conf=0.2,
                        verbose=False
                    )[0]

                    # Support both Classification models (.probs) and Detection models (.boxes)
                    if prediction.probs is not None:
                        class_id = int(prediction.probs.top1)
                        confidence = float(prediction.probs.top1conf)
                        class_name = model.names[class_id]
                        label = f"{eye_name}: {class_name} ({confidence:.2f})"
                    elif prediction.boxes is not None and len(prediction.boxes) > 0:
                        best_box = max(prediction.boxes, key=lambda b: float(b.conf[0]))
                        class_id = int(best_box.cls[0])
                        confidence = float(best_box.conf[0])
                        class_name = model.names[class_id]
                        label = f"{eye_name}: {class_name} ({confidence:.2f})"
                    else:
                        label = f"{eye_name}: Detecting..."

                    # 8. Display prediction
                    cv2.rectangle(
                        frame,
                        (x_min, y_min),
                        (x_max, y_max),
                        (0, 255, 0),
                        2
                    )

                    cv2.putText(
                        frame,
                        label,
                        (x_min, max(20, y_min - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 0),
                        2
                    )

        cv2.imshow("Eye State Classification", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()
