from ..common.model import FeatureSpec
from .parameters import ClothParameters
from .shapes import target_shape

SPEC = FeatureSpec('cloth', 'Kragenbereich', ClothParameters,
    ['Kragen äußerer Rand links oben','Kragen äußerer Rand links unten','Kragen äußerer Rand unten Mitte','Kragen äußerer Rand rechts unten','Kragen äußerer Rand rechts oben','Kragenöffnung rechts oben','Kragenöffnung tiefster Punkt Mitte','Kragenöffnung links oben'],
    tuple(range(8)),
    {'neutral':{},'wider-collar':{'collar_width':1.1},'deeper-collar':{'collar_depth':0.03}}, target_shape, paired=False)
