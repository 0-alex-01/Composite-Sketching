from ..common.model import FeatureSpec
from .parameters import BrowParameters
from .shapes import target_shape

SPEC = FeatureSpec('eyebrows', 'Augenbrauen', BrowParameters,
    ['Innerer Ansatz oben (Nasenseite)','Oberer Rand innen bei einem Drittel','Oberer Rand Bogenspitze bei zwei Dritteln','Äußeres Ende oben','Äußeres Ende unten','Unterer Rand außen bei zwei Dritteln','Unterer Rand innen bei einem Drittel','Innerer Ansatz unten (Nasenseite)'],
    tuple(range(8)),
    {'neutral':{},'higher-arch':{'arch':0.03},'flatter':{'arch':-0.03},'thicker':{'height':1.15}}, target_shape, paired=True)
