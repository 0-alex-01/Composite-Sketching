from ..common.model import FeatureSpec
from ..lips.model import SPEC as LIPS
from .parameters import LowerLipParameters
from .shapes import target_shape

SPEC = FeatureSpec('lower_lip', 'Unterlippe', LowerLipParameters, LIPS.labels, LIPS.outline,
    {'neutral':{},'fuller':{'lower_thickness':1.2},'fuller-center':{'lower_center_fullness':1.1}}, target_shape)
