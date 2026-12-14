"""
Real-time, locally run object recognition from a webcam using YOLO11.

Setup:
    pip install ultralytics opencv-python
    (install PyTorch first with the CUDA build from pytorch.org for GPU use)

Run:
    python camera_detect.py
    python camera_detect.py --camera 1 --model yolo11s.pt --conf 0.4

Press 'q' in the video window to quit.
"""


import argparse
import time

import cv2
import torch
from ultralytics import YOLO


def pick_device():
    if torch.cuda.is_available():
        return "cuda:0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main():
    parser = argparse.ArgumentParser(
        description="Real-time YOLO object detection and tracking"
    )

    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--model", default="yolo11s.pt")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--tracker", default="botsort.yaml",
                        choices=["botsort.yaml", "bytetrack.yaml"])

    args = parser.parse_args()

    device = pick_device()
    use_half = device.startswith("cuda")

    print(f"Using device: {device}")

    if device.startswith("cuda"):
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Load YOLO model
    model = YOLO(args.model)

    # Open camera
    cap = cv2.VideoCapture(args.camera)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera {args.camera}")

    print("Starting object tracking...")
    print(f"Model: {args.model}")
    print(f"Tracker: {args.tracker}")
    print(f"Inference size: {args.imgsz}")

    prev = time.perf_counter()
    fps = 0.0

    try:
        while True:
            ok, frame = cap.read()

            if not ok:
                print("Failed to read camera frame.")
                break

            # Run persistent object tracking
            results = model.track(
                source=frame,
                persist=True,
                tracker=args.tracker,
                device=device,
                half=use_half,
                imgsz=args.imgsz,
                conf=args.conf,
                iou=args.iou,
                verbose=False
            )

            result = results[0]

            # Draw boxes, class names, and tracking IDs
            annotated = result.plot(
                conf=True,
                labels=True,
                boxes=True
            )

            # Calculate smoothed FPS
            now = time.perf_counter()
            instant_fps = 1.0 / max(now - prev, 1e-6)
            fps = 0.9 * fps + 0.1 * instant_fps
            prev = now

            # Count currently tracked objects
            tracked_count = 0

            if result.boxes is not None and result.boxes.id is not None:
                tracked_count = len(result.boxes.id)

            cv2.putText(
                annotated,
                f"FPS: {fps:.1f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            cv2.putText(
                annotated,
                f"Tracked Objects: {tracked_count}",
                (10, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            cv2.imshow(
                "YOLO Object Tracking - Press Q to quit",
                annotated
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

