from ..common.model import FeatureSpec
from .parameters import EarParameters
from .shapes import target_shape

SPEC = FeatureSpec('ears', 'Ohren', EarParameters, (
    'Ohrspitze oben', 'Oberer äußerer Ohrrand', 'Äußerster seitlicher Ohrrand',
    'Unterer äußerer Ohrrand', 'Ohrläppchen: tiefster Punkt', 'Läppchenansatz innen',
    'Tragus / innerer Rand am Gehörgang', 'Oberer Ohransatz am Kopf'), tuple(range(8)),
    {'neutral': {}, 'smaller': {'size': .82}, 'larger': {'size': 1.18},
     'narrower': {'width': .8}, 'wider': {'width': 1.2},
     'protruding': {'protrusion': .18}, 'tucked': {'protrusion': -.18},
     'small-lobes': {'lobe_size': .8}, 'long-lobes': {'lobe_length': 1.25}}, target_shape, paired=True)
