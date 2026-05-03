from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass
class Detection:
    label: str
    confidence: float
    bbox: tuple[float, float, float, float]
    frame_width: int
    frame_height: int
    position: str = "unknown"
    proximity: str = "unknown"
    risk_score: float = 0.0
    risk_level: str = "low"


def estimate_position(bbox: tuple[float, float, float, float], frame_width: int) -> str:
    x1, _, x2, _ = bbox
    centre_x = (x1 + x2) / 2
    if centre_x < frame_width / 3:
        return "left"
    if centre_x > 2 * frame_width / 3:
        return "right"
    return "centre"


def estimate_proximity(bbox: tuple[float, float, float, float], frame_width: int, frame_height: int) -> str:
    x1, y1, x2, y2 = bbox
    box_area = max(0, x2 - x1) * max(0, y2 - y1)
    frame_area = frame_width * frame_height
    ratio = box_area / frame_area if frame_area else 0
    if ratio >= 0.25:
        return "near"
    if ratio >= 0.08:
        return "medium distance"
    return "far"


def proximity_weight(proximity: str) -> float:
    return {
        "near": 1.0,
        "medium distance": 0.65,
        "far": 0.35,
        "unknown": 0.2,
    }.get(proximity, 0.2)


def risk_level(score: float, high_threshold: float = 0.60, medium_threshold: float = 0.35) -> str:
    if score >= high_threshold:
        return "high"
    if score >= medium_threshold:
        return "medium"
    return "low"


def enrich_detections(
    detections: Iterable[Detection],
    object_weights: dict[str, float],
    high_threshold: float = 0.60,
    medium_threshold: float = 0.35,
) -> list[Detection]:
    enriched: list[Detection] = []
    for d in detections:
        d.position = estimate_position(d.bbox, d.frame_width)
        d.proximity = estimate_proximity(d.bbox, d.frame_width, d.frame_height)
        obj_weight = object_weights.get(d.label, 0.25)
        d.risk_score = round(float(d.confidence) * obj_weight * proximity_weight(d.proximity), 3)
        d.risk_level = risk_level(d.risk_score, high_threshold, medium_threshold)
        enriched.append(d)
    return enriched
