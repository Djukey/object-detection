import cv2
import time
from ultralytics import YOLO

print("Loading YOLOv8n model...")
model = YOLO("yolov8n.pt")
print("Model loaded.")

#video_source = 0

USE_WEBCAM = False

if USE_WEBCAM:
    video_source = 0
else:
    video_source = "sample_video.mp4"


cap = cv2.VideoCapture(video_source)

if not cap.isOpened():
    print("Error: Could not open video source.")
    exit()

print("Starting real-time detection. Press 'q' to quit.")

prev_time = time.time()

while True:
    success, frame = cap.read()
    if not success:
        print("Could not read frame. Exiting.")
        break

    results = model(frame, verbose=False)

    annotated_frame = results[0].plot()

    current_time = time.time()
    fps = 1.0 / (current_time - prev_time)
    prev_time = current_time

    cv2.putText(annotated_frame, f"FPS: {fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

    cv2.imshow("YOLOv8 Real-Time Detection - press q to quit", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Application closed cleanly.")