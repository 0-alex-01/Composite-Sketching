from ..common.model import FeatureSpec
from .parameters import NoseParameters
from .shapes import target_shape

SPEC = FeatureSpec('nose', 'Nase', NoseParameters, (
    'Nasenwurzel oben (Mitte)', 'Nasenrücken: Bildlinker Rand', 'Nasenrücken: Bildrechter Rand',
    'Nasenspitze: Bildlinker Rand', 'Nasenspitze: Mitte', 'Nasenspitze: Bildrechter Rand',
    'Nasenflügel: äußerster Bildlinker Rand', 'Nasenflügel: äußerster Bildrechter Rand',
    'Bildlinkes Nasenloch: Mitte', 'Bildrechtes Nasenloch: Mitte', 'Nasenunterkante (Mitte)'),
    (0, 1, 3, 6, 10, 7, 5, 2),
    {'neutral': {}, 'narrower': {'width': .82}, 'wider': {'width': 1.18},
     'shorter': {'height': .85}, 'longer': {'height': 1.15},
     'tip-up': {'tip_lift': .08}, 'tip-down': {'tip_lift': -.08},
     'narrow-bridge': {'bridge_width': .8}, 'narrow-wings': {'alar_width': .8}}, target_shape)
