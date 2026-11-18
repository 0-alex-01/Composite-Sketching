from ..common.model import FeatureSpec
from .parameters import LipParameters
from .shapes import target_shape

SPEC = FeatureSpec('lips', 'Lippen', LipParameters, (
    'Bildlinker Mundwinkel', 'Oberlippe außen: links', 'Amorbogen: linke Spitze',
    'Amorbogen: mittlere Vertiefung', 'Amorbogen: rechte Spitze', 'Oberlippe außen: rechts',
    'Bildrechter Mundwinkel', 'Unterlippe außen: rechts', 'Unterlippe außen: Mitte',
    'Unterlippe außen: links', 'Innere Oberlippenkante: Mitte (Mundspalt)',
    'Innere Unterlippenkante: Mitte (Mundspalt)'), tuple(range(10)),
    {'neutral': {}, 'fuller': {'upper_thickness': 1.3, 'lower_thickness': 1.3},
     'thinner': {'upper_thickness': .75, 'lower_thickness': .75},
     'upper-fuller': {'upper_thickness': 1.3}, 'lower-fuller': {'lower_thickness': 1.3},
     'wider': {'width': 1.15}, 'narrower': {'width': .85},
     'smile': {'corner_lift': .04}, 'frown': {'corner_lift': -.04},
     'cupid-bow': {'cupid_lift': .08, 'cupid_width': 1.15}}, target_shape)
