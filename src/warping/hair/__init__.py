"""Haarkontur: manually annotated local warping."""
from .parameters import HairParameters
from .model import SPEC
from ..common.deformation import warp_regions

def warp_hair(image, region, parameters=None, **kwargs):
    return warp_regions(image, {'hair': region}, {'hair': parameters if parameters is not None else HairParameters()}, SPEC, **kwargs)
