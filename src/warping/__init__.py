"""Manually annotated local face-segment editors and serializable controls."""

# Public, serializable interface for a future GUI or prompt-to-parameter layer.
from .eyes import EyeParameters, PRESETS, warp_eyes
from .nose import NoseParameters, warp_nose
from .lips import LipParameters, warp_lips
from .ears import EarParameters, warp_ears
from .neck import NeckParameters, warp_neck
from .face import FaceParameters, warp_face
from .cloth import ClothParameters, warp_cloth
from .eyebrows import BrowParameters, warp_eyebrows
from .hair import HairParameters, warp_hair
from .mouth import MouthParameters, warp_mouth
from .upper_lip import UpperLipParameters, warp_upper_lip
from .lower_lip import LowerLipParameters, warp_lower_lip

__all__ = ['EyeParameters', 'PRESETS', 'warp_eyes', 'NoseParameters', 'warp_nose',
           'LipParameters', 'warp_lips', 'EarParameters', 'warp_ears',
           'NeckParameters', 'warp_neck', 'FaceParameters', 'warp_face',
           'ClothParameters', 'warp_cloth', 'BrowParameters', 'warp_eyebrows',
           'HairParameters', 'warp_hair', 'MouthParameters', 'warp_mouth',
           'UpperLipParameters', 'warp_upper_lip', 'LowerLipParameters', 'warp_lower_lip']
