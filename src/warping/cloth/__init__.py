"""Kragenbereich: manually annotated local warping."""
from .parameters import ClothParameters
from .model import SPEC
from ..common.deformation import warp_regions

def warp_cloth(image, region, parameters=None, **kwargs):
    return warp_regions(image, {'cloth': region}, {'cloth': parameters if parameters is not None else ClothParameters()}, SPEC, **kwargs)
