"""Persistent isolated MediaPipe process; one loaded detector per import run."""
import json
import sys
from src.landmarks.detector import FaceLandmarkDetector, load_image


def main():
    with FaceLandmarkDetector() as detector:
        for line in sys.stdin:
            try:
                request = json.loads(line)
                result = detector.detect(load_image(request['path']))
            except Exception as error:
                result = dict(error=str(error))
            print(json.dumps(result,allow_nan=False),flush=True)


if __name__ == '__main__':
    main()
