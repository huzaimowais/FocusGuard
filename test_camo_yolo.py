import argparse
import time

import cv2
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test Camo Studio camera with YOLOv8")
    parser.add_argument("--source", type=int, default=0, help="Camera index for the Camo virtual webcam")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="Path to YOLO weights")
    parser.add_argument("--confidence", type=float, default=0.25, help="Detection confidence threshold")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = YOLO(args.model)

    capture = cv2.VideoCapture(args.source, cv2.CAP_DSHOW)
    if not capture.isOpened():
        raise RuntimeError(
            f"Could not open camera index {args.source}. Try 1, 2, or 3 if Camo is on a different device index."
        )

    print(f"Using camera index: {args.source}")
    print("Press q to quit.")

    last_time = time.time()

    while True:
        success, frame = capture.read()
        if not success:
            print("Failed to read frame from camera.")
            break

        results = model.predict(frame, conf=args.confidence, verbose=False)
        annotated = results[0].plot()

        current_time = time.time()
        fps = 1.0 / max(current_time - last_time, 1e-6)
        last_time = current_time

        cv2.putText(
            annotated,
            f"FPS: {fps:.1f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

        cv2.imshow("Camo Studio + YOLOv8", annotated)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    capture.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()