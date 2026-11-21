"""Hals: manually annotated local warping."""
from .parameters import NeckParameters
from .model import SPEC
from ..common.deformation import warp_regions

def warp_neck(image, region, parameters=None, **kwargs):
    return warp_regions(image, {'neck': region}, {'neck': parameters if parameters is not None else NeckParameters()}, SPEC, **kwargs)
