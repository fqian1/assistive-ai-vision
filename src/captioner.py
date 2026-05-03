from __future__ import annotations

from collections import Counter
from .risk_analyser import Detection


def build_scene_description(detections: list[Detection]) -> str:
    if not detections:
        return "No important objects were detected. The path appears clear, but please proceed carefully."

    detections = sorted(detections, key=lambda d: d.risk_score, reverse=True)
    counts = Counter(d.label for d in detections)
    object_summary = ", ".join(f"{count} {label}" if count == 1 else f"{count} {label}s" for label, count in counts.items())

    top = detections[:3]
    details = []
    for d in top:
        details.append(f"a {d.label} {d.proximity} on the {d.position}")

    highest = top[0]
    if highest.risk_level == "high":
        safety = "Caution: there may be an obstacle or hazard nearby."
    elif highest.risk_level == "medium":
        safety = "Some objects may require attention."
    else:
        safety = "No major immediate hazard was detected."

    return f"Detected {object_summary}. I can see {', '.join(details)}. {safety}"
