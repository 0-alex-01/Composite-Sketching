from ..common.model import FeatureSpec
from ..lips.model import SPEC as LIPS
from .parameters import MouthParameters
from .shapes import target_shape

SPEC = FeatureSpec('mouth', 'Mundinnenraum', MouthParameters, LIPS.labels, LIPS.outline,
    {'neutral':{},'more-open':{'opening':1.15},'less-open':{'opening':0.85}}, target_shape)
