from ..common.model import FeatureSpec
from .parameters import NeckParameters
from .shapes import target_shape

SPEC = FeatureSpec('neck', 'Hals', NeckParameters,
    ['Oben links unter dem Kiefer','Linke Halskontur Mitte','Links am Schulteransatz','Untere Halsmitte oberhalb des Kragens','Rechts am Schulteransatz','Rechte Halskontur Mitte','Oben rechts unter dem Kiefer','Obere Halsmitte unter dem Kinn'],
    tuple(range(8)),
    {'neutral':{},'narrower':{'width':0.9},'longer':{'height':1.1},'curved':{'curve':0.03}}, target_shape, paired=False)
