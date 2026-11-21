from .parameters import UpperLipParameters
from .model import SPEC
from ..common.deformation import warp_regions

def warp_upper_lip(image, region, parameters=None, **kwargs):
    return warp_regions(image, {'upper_lip': region},
                        {'upper_lip': parameters if parameters is not None else UpperLipParameters()}, SPEC, **kwargs)
