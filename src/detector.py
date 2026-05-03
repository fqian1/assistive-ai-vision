from __future__ import annotations

from pathlib import Path
import cv2
from .risk_analyser import Detection


class YOLODetector:
    def __init__(self, weights: str = "yolo11n.pt", confidence_threshold: float = 0.35):
        self.weights = weights
        self.confidence_threshold = confidence_threshold
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError("Install ultralytics with: pip install ultralytics") from exc
        self.model = YOLO(weights)

    def detect(self, image) -> list[Detection]:
        height, width = image.shape[:2]
        results = self.model.predict(image, conf=self.confidence_threshold, verbose=False)
        detections: list[Detection] = []
        if not results:
            return detections
        result = results[0]
        names = result.names
        for box in result.boxes:
            cls_id = int(box.cls[0])
            label = names[cls_id]
            conf = float(box.conf[0])
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
            detections.append(Detection(label=label, confidence=conf, bbox=(x1, y1, x2, y2), frame_width=width, frame_height=height))
        return detections


def draw_detections(image, detections: list[Detection]):
    output = image.copy()
    for d in detections:
        x1, y1, x2, y2 = map(int, d.bbox)
        cv2.rectangle(output, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"{d.label} {d.confidence:.2f} {d.position} {d.risk_level}"
        cv2.putText(output, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
    return output
