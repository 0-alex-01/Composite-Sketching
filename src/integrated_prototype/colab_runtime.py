"""Direct in-kernel Colab models; no HTTP service or tunnel is involved."""
from .session import IntegratedSession, ExistingTools


class LazyActions:
    def __init__(self):
        self.engine = None

    def interpret(self, text):
        if self.engine is None:
            from src.face_actions.prepare_colab import build_payload
            from src.face_actions.runtime import load_engine
            self.engine = load_engine(build_payload())
        return self.engine.interpret(text)


class CachedLandmarks:
    def __init__(self):
        self.detector = None

    def __call__(self, image):
        if self.detector is None:
            from src.landmarks.model import download_model
            from src.landmarks.detector import FaceLandmarkDetector
            download_model()
            self.detector = FaceLandmarkDetector()
        return self.detector.detect(image)


def create_session(workspace):
    from src.appearance.inpainting import SdxlInpainter
    from src.appearance.masks import MaskProvider
    detect = CachedLandmarks()
    tools = ExistingTools(detect=detect, masks=MaskProvider(landmark_detector=detect),
                          inpainter=SdxlInpainter())
    return IntegratedSession(workspace, engine=LazyActions(), tools=tools)
