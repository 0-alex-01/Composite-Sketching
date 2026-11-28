"""Small MediaPipe subprocess entry point for the existing isolated environment."""
import argparse
import json
from pathlib import Path
from src.landmarks.detector import FaceLandmarkDetector, load_image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with FaceLandmarkDetector() as detector:
        detection = detector.detect(load_image(args.image))
    args.output.write_text(json.dumps(detection, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
