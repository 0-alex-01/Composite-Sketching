"""Persistent isolated MediaPipe process; one loaded detector per import run."""
import json
import sys
from src.landmarks.detector import FaceLandmarkDetector, load_image


def main():
    hand=None
    with FaceLandmarkDetector() as detector:
        for line in sys.stdin:
            try:
                request = json.loads(line)
                if request.get('hand_model') and hand is None:
                    from .occlusion import HandDetector
                    try:hand=HandDetector(request['hand_model'])
                    except Exception as error:
                        print(json.dumps(dict(infrastructure_error=str(error))),flush=True)
                        continue
                image=load_image(request['path'])
                result = detector.detect(image)
                if request.get('hand_model'):
                    result['occlusions']=dict(hands=hand.detect(image,result['pixel_xy']))
            except Exception as error:
                result = dict(error=str(error))
            print(json.dumps(result,allow_nan=False),flush=True)
    if hand is not None:hand.close()


if __name__ == '__main__':
    main()
