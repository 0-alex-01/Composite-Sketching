"""Independent hand overlap and semantic visibility signals, never a proof of absence."""
import hashlib
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.spatial import ConvexHull, QhullError

VERSION = 'occlusion-signals-v1'
FEATURES = dict(eyes=[33,160,158,133,362,385,387,263,373,380,145],
                nose=[168,98,2,327], mouth=[61,40,0,270,291,321,17,91])
FACE = [10,54,127,234,172,176,152,400,397,454,356,284]
HAND_URL = ('https://storage.googleapis.com/mediapipe-models/hand_landmarker/'
            'hand_landmarker/float16/1/hand_landmarker.task')


def polygon_mask(points, size, *, hull=False):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError('Ungültige Verdeckungspunkte.')
    if hull:
        try:
            points = points[ConvexHull(points).vertices]
        except QhullError:
            return np.zeros(size[::-1], dtype=bool)
    mask = Image.new('L', size)
    ImageDraw.Draw(mask).polygon([tuple(point) for point in points], fill=255)
    return np.asarray(mask) > 0


def hand_overlap(points, hands, size):
    points = np.asarray(points, dtype=float)
    covered = Image.new('L', size)
    combined = np.zeros(size[::-1], dtype=bool)
    for hand in hands:
        combined |= polygon_mask(hand, size, hull=True)
    # A small uncertainty margin around the 21-point convex hull. This can
    # overestimate gaps between fingers; the manifest labels it as a proxy.
    covered = Image.fromarray(combined.astype('uint8')*255).filter(ImageFilter.MaxFilter(5))
    covered = np.asarray(covered) > 0
    regions = dict(face=FACE, **FEATURES)
    return dict(hands_detected=len(hands),
                overlap={name:float((covered & (region := polygon_mask(points[ids],size,hull=True))).sum()/max(1,region.sum()))
                         for name,ids in regions.items()},
                method='dilated-convex-hand-hull-over-facial-regions')


class HandDetector:
    def __init__(self, path):
        import mediapipe as mp
        path=Path(path)
        if not path.is_file():
            raise ValueError('Handmodell fehlt; kein automatischer Download: '+str(path))
        self.mp=mp
        self.sha256=hashlib.sha256(path.read_bytes()).hexdigest()
        self.detector=mp.tasks.vision.HandLandmarker.create_from_options(
            mp.tasks.vision.HandLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(path)),
                running_mode=mp.tasks.vision.RunningMode.IMAGE,num_hands=4,
                min_hand_detection_confidence=.5,min_hand_presence_confidence=.5))

    def detect(self,image,points):
        result=self.detector.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(image.convert('RGB'),dtype=np.uint8)))
        hands=[[[point.x*image.width,point.y*image.height] for point in hand] for hand in result.hand_landmarks]
        return dict(hand_overlap(points,hands,image.size),model_sha256=self.sha256,mediapipe_version=self.mp.__version__)

    def close(self):
        self.detector.close()


def semantic_signals(points, labels, names, confidence=None):
    labels=np.asarray(labels)
    size=labels.shape[::-1]
    points=np.asarray(points)
    names=list(names)
    select=lambda wanted:np.isin(labels,[i for i,name in enumerate(names) if name in wanted])
    expected=dict(eyes=('le','re','eyeg'),nose=('nose',),mouth=('ulip','llip','imouth'))
    visibility={}
    for name,ids in FEATURES.items():
        region=polygon_mask(points[ids],size,hull=True)
        visibility[name]=float((region & select(expected[name])).sum()/max(1,region.sum()))
    face=polygon_mask(points[FACE],size,hull=True)
    values=dict(visibility=visibility,hair_overlap=float((face & select(('hair',))).sum()/max(1,face.sum())),
                glasses_fraction=float((face & select(('eyeg',))).sum()/max(1,face.sum())),
                method='FACER-semantic-coverage-proxy',sunglasses_vs_clear_glasses='unknown',
                objects_and_face_masks='unknown')
    if confidence is not None:
        values['mean_face_confidence']=float(np.asarray(confidence)[face].mean()) if face.any() else None
    return values


def semantic_identity():
    import torch
    cache=Path(torch.hub.get_dir())/'checkpoints'
    required=('mobilenet0.25_Final.pth','face_parsing.farl.celebm.main_ema_181500_jit.pt')
    missing=[name for name in required if not (cache/name).is_file()]
    if missing:
        raise ValueError('FACER-Cache unvollständig; vorher in Colab provisionieren: '+', '.join(missing))
    weights={}
    for name in required:
        with (cache/name).open('rb') as stream:weights[name]=hashlib.file_digest(stream,'sha256').hexdigest()
    return weights


class SemanticOcclusions:
    def __init__(self,identity=None):
        # Check assets BEFORE the historical constructor can download them.
        self.weights=identity or semantic_identity()
        from src.integrated_prototype.resources import require_ram
        require_ram(1_800_000_000,'optionale FACER-Verdeckungsprüfung')
        from src.segmentation.segmentation_utils import FaceSegmenter
        self.segmenter=FaceSegmenter(device='cpu')

    def __call__(self,image,detection):
        labels,confidence=self.segmenter.segment_with_confidence(image,face_landmarks=detection['pixel_xy'])
        return dict(semantic_signals(detection['pixel_xy'],labels,self.segmenter.parser.label_names,confidence),weights=self.weights)


def review_reasons(signals, config):
    reasons=[]
    hands=signals.get('hands',{})
    if hands.get('overlap') and max(hands['overlap'].values())>config['max_hand_overlap']:
        reasons.append('hand_overlaps_face')
    semantic=signals.get('semantic',{})
    for name,value in semantic.get('visibility',{}).items():
        if value<config['min_semantic_visibility']:
            reasons.append('semantic_visibility_'+name)
    if semantic.get('hair_overlap',0)>config['max_hair_overlap']:
        reasons.append('hair_overlaps_face')
    if semantic.get('glasses_fraction',0)>.003 and config['review_glasses']:
        reasons.append('glasses_need_review')
    return reasons
