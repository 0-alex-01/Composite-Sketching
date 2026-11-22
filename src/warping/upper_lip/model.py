from ..common.model import FeatureSpec
from ..lips.model import SPEC as LIPS
from .parameters import UpperLipParameters
from .shapes import target_shape

SPEC = FeatureSpec('upper_lip', 'Oberlippe', UpperLipParameters, LIPS.labels, LIPS.outline,
    {'neutral':{},'fuller':{'upper_thickness':1.2},'cupid-bow':{'cupid_lift':0.04}}, target_shape)
