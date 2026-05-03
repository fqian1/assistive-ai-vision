from src.risk_analyser import Detection, enrich_detections, estimate_position, estimate_proximity, risk_level


def test_position_left_centre_right():
    assert estimate_position((0, 0, 100, 100), 900) == "left"
    assert estimate_position((350, 0, 550, 100), 900) == "centre"
    assert estimate_position((800, 0, 890, 100), 900) == "right"


def test_proximity_estimation():
    assert estimate_proximity((0, 0, 800, 600), 800, 600) == "near"
    assert estimate_proximity((0, 0, 250, 200), 800, 600) == "medium distance"
    assert estimate_proximity((0, 0, 50, 50), 800, 600) == "far"


def test_risk_level():
    assert risk_level(0.8) == "high"
    assert risk_level(0.4) == "medium"
    assert risk_level(0.1) == "low"


def test_enrich_detections_adds_risk_fields():
    d = Detection(label="car", confidence=0.9, bbox=(0, 0, 700, 500), frame_width=800, frame_height=600)
    enriched = enrich_detections([d], {"car": 1.0})[0]
    assert enriched.position == "centre"
    assert enriched.proximity == "near"
    assert enriched.risk_level == "high"
