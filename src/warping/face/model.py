from ..common.model import FeatureSpec
from .parameters import FaceParameters
from .shapes import target_shape

SPEC = FeatureSpec('face', 'Gesichtskontur', FaceParameters,
    ['Haaransatz Mitte','Stirnkontur links oben','Linke Schläfe','Linke Wange breiteste Stelle','Linker Kieferwinkel','Kinn links','Kinn tiefster Punkt Mitte','Kinn rechts','Rechter Kieferwinkel','Rechte Wange breiteste Stelle','Rechte Schläfe','Stirnkontur rechts oben'],
    tuple(range(12)),
    {'neutral':{},'narrower':{'width':0.95},'wider-jaw':{'jaw_width':1.08},'longer-chin':{'chin_length':0.03}}, target_shape, paired=False)
