import cv2
import torch
from ultralytics import YOLO

print("=" * 60)
print("WEEK 7 ENVIRONMENT VERIFICATION")
print("=" * 60)

print("\nLibrary versions:")
print("  OpenCV:    ", cv2.__version__)
print("  PyTorch:   ", torch.__version__)
print("  CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("  GPU:       ", torch.cuda.get_device_name(0))

print("\nLoading YOLOv8n model (first run downloads ~6 MB)...")
model = YOLO("yolov8n.pt")
print("  YOLO loaded successfully")
print("  Model task:", model.task)
print("  Number of classes:", len(model.names))
print("  Example classes:", list(model.names.values())[:10])

print("\n" + "=" * 60)
print("All systems ready for real-time object detection!")
print("=" * 60)