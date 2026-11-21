from ..common.model import FeatureSpec
from .parameters import HairParameters
from .shapes import target_shape

SPEC = FeatureSpec('hair', 'Haarkontur', HairParameters,
    ['Außenkontur links unten an der Schläfe','Außenkontur links Mitte','Außenkontur links oben','Außenkontur oben Mitte','Außenkontur rechts oben','Außenkontur rechts Mitte','Außenkontur rechts unten an der Schläfe','Haaransatz rechts','Haaransatz mittig rechts','Haaransatz Mitte','Haaransatz mittig links','Haaransatz links'],
    tuple(range(12)),
    {'neutral':{},'more-volume':{'left_volume':1.08,'right_volume':1.08,'top_height':1.08},'higher-hairline':{'hairline_lift':0.03}}, target_shape, paired=False)
