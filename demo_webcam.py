from __future__ import annotations

import time
import cv2

from src.captioner import build_scene_description
from src.detector import YOLODetector, draw_detections
from src.risk_analyser import enrich_detections
from src.speech import speak
from src.utils import load_config


def main():
    config = load_config("config.yaml")
    detector = YOLODetector(config["model"]["yolo_weights"], config["model"]["confidence_threshold"])
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not access webcam")

    last_spoken = 0
    print("Press q to quit.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        start = time.time()
        detections = detector.detect(frame)
        detections = enrich_detections(detections, config["risk"]["object_weights"])
        description = build_scene_description(detections)
        annotated = draw_detections(frame, detections)
        fps = 1.0 / max(time.time() - start, 1e-6)
        cv2.putText(annotated, f"FPS: {fps:.1f}", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.imshow("Assistive AI Vision", annotated)

        if time.time() - last_spoken > 5:
            print(description)
            speak(description, enabled=config["runtime"].get("enable_speech", False))
            last_spoken = time.time()

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
