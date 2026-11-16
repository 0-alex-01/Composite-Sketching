"""Lip warping interface."""
from .parameters import LipParameters
from .model import SPEC
from ..common.deformation import warp_regions


def warp_lips(image, region, parameters=None, **kwargs):
    return warp_regions(image, {'lips': region}, {'lips': parameters or LipParameters()}, SPEC, **kwargs)
