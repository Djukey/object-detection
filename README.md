# object-detection

Teaching a computer to see in real-life

**HOW IT WORK**

Object detection answers two questions at once. Where is each object in the frame, and what is on each one?
The system works and has five stages

- Capture frame from sources (video or MP4)
  
- Send the frame to YOLOv8n running on my NVIDIA RTX  3050Ti
  
- Bounding boxes and class labels using Ultralytics
  
- Calculate FPS
  
- Display the result in a window. Press q to quit


The whole thing is one Python script with a USE_WEBCAM = True/False flag at the top.

**NEEDS**

Python 

Ultralytics

OpenCV

NVIDIA GPU with CUDA

**How to run it** 

python object_detection.py 

**Ethical consideration**

Smart surveillance is not a neural technology. It is a risk to believe it is.

YOLO is trained on the COCO dataset, which has uneven demographics.

Privacy and consent matter too.

Always have a human in the loop. 
