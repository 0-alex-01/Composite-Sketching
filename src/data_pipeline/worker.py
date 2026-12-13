"""Persistent CPU worker; load models once, only when an image needs inference."""
import json
import sys
from pathlib import Path
from src.landmarks.detector import FaceLandmarkDetector, load_image


def main():
    protocol=sys.stdout
    sys.stdout=sys.stderr  # Library diagnostics must never corrupt JSON IPC.
    hand=detector=semantic=None
    def detect(image,_path):
        nonlocal detector,hand
        try:
            if detector is None:detector=FaceLandmarkDetector()
            if request.get('hand_model') and hand is None:
                from .occlusion import HandDetector
                hand=HandDetector(request['hand_model'])
        except Exception as error:
            raise RuntimeError('Modell konnte nicht initialisiert werden: '+str(error)) from error
        try:result=detector.detect(image)
        except ValueError as error:return dict(error=str(error))
        if request.get('hand_model'):
            result['occlusions']=dict(hands=hand.detect(image,result['pixel_xy']))
        return result
    try:
        for line in sys.stdin:
            request={}
            try:
                request = json.loads(line)
                if request.get('operation')=='filter':
                    from .processing import inspect_file
                    config=request['config']
                    if config['segment_occlusions'] and semantic is None:
                        from .occlusion import SemanticOcclusions
                        semantic=SemanticOcclusions(identity=request.get('semantic_weights'))
                    result=inspect_file(Path(request['path']),config,request['version'],
                                        request.get('previous'),detect,semantic)
                else:
                    result=detect(load_image(request['path']),Path(request['path']))
            except RuntimeError as error:
                result=dict(infrastructure_error=str(error))
            except Exception as error:
                # Filter-process failures must stop the run, not label an image
                # rejected merely because the model or its environment failed.
                result=(dict(infrastructure_error=str(error)) if request.get('operation')=='filter'
                        else dict(error=str(error)))
            print(json.dumps(result,allow_nan=False),file=protocol,flush=True)
    finally:
        if hand is not None:hand.close()
        if detector is not None:detector.close()


if __name__ == '__main__':
    main()
