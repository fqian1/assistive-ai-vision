from __future__ import annotations

class OptionalSegmenter:
    """Placeholder for SAM-style segmentation extension.

    The main assessed prototype works without segmentation. This class documents where SAM 3,
    SAM 2, or another segmentation model can be integrated for more precise object masks.
    """

    def __init__(self, enabled: bool = False):
        self.enabled = enabled

    def segment(self, image, detections):
        return None
