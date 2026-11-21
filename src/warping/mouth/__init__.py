from .parameters import MouthParameters
from .model import SPEC
from ..common.deformation import warp_regions

def warp_mouth(image, region, parameters=None, **kwargs):
    return warp_regions(image, {'mouth': region},
                        {'mouth': parameters if parameters is not None else MouthParameters()}, SPEC, **kwargs)
