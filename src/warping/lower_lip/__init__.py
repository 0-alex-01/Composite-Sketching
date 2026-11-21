from .parameters import LowerLipParameters
from .model import SPEC
from ..common.deformation import warp_regions

def warp_lower_lip(image, region, parameters=None, **kwargs):
    return warp_regions(image, {'lower_lip': region},
                        {'lower_lip': parameters if parameters is not None else LowerLipParameters()}, SPEC, **kwargs)
