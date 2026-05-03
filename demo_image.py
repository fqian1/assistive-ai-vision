from __future__ import annotations

import argparse
from pathlib import Path
import cv2

from src.captioner import build_scene_description
from src.detector import YOLODetector, draw_detections
from src.risk_analyser import enrich_detections
from src.speech import speak
from src.utils import append_csv, ensure_dir, load_config, timestamp


def run_image_demo(image_path: str, config_path: str = "config.yaml") -> str:
    config = load_config(config_path)
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    detector = YOLODetector(config["model"]["yolo_weights"], config["model"]["confidence_threshold"])
    detections = detector.detect(image)
    detections = enrich_detections(
        detections,
        config["risk"]["object_weights"],
        config["risk"]["high_risk_threshold"],
        config["risk"]["medium_risk_threshold"],
    )
    description = build_scene_description(detections)
    print(description)

    if config["runtime"].get("save_annotated_images", True):
        out_dir = ensure_dir("outputs/annotated_images")
        annotated = draw_detections(image, detections)
        out_path = out_dir / f"annotated_{timestamp()}_{Path(image_path).name}"
        cv2.imwrite(str(out_path), annotated)
        print(f"Annotated image saved to: {out_path}")

    if config["runtime"].get("log_csv", True):
        rows = [
            {
                "image": image_path,
                "label": d.label,
                "confidence": round(d.confidence, 3),
                "position": d.position,
                "proximity": d.proximity,
                "risk_score": d.risk_score,
                "risk_level": d.risk_level,
                "description": description,
            }
            for d in detections
        ]
        append_csv("outputs/logs/detections.csv", rows)

    speak(description, enabled=config["runtime"].get("enable_speech", False))
    return description


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, help="Input image path")
    parser.add_argument("--config", default="config.yaml", help="Config file path")
    args = parser.parse_args()
    run_image_demo(args.image, args.config)
