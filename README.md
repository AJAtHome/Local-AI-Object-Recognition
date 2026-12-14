Real-time, locally run object recognition from a webcam using Ultralytics YOLO11.

Setup:
    pip install ultralytics opencv-python
    (install PyTorch first with the CUDA build from pytorch.org for GPU use)

Run:
    python camera_detect.py
    python camera_detect.py --camera 1 --model yolo11s.pt --conf 0.4

Press 'q' in the video window to quit.

**Highly recommended to use a dedicated GPU.
