from __future__ import annotations

import argparse
from demo_image import run_image_demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Assistive AI Vision main entry point")
    parser.add_argument("--image", required=True, help="Path to input image")
    args = parser.parse_args()
    run_image_demo(args.image)
