from src.captioner import build_scene_description
from src.risk_analyser import Detection


def test_empty_scene_caption():
    text = build_scene_description([])
    assert "No important objects" in text


def test_caption_mentions_object_position_and_risk():
    d = Detection(
        label="chair",
        confidence=0.8,
        bbox=(300, 100, 500, 500),
        frame_width=800,
        frame_height=600,
        position="centre",
        proximity="near",
        risk_score=0.56,
        risk_level="medium",
    )
    text = build_scene_description([d])
    assert "chair" in text
    assert "centre" in text
    assert "attention" in text
