"""Nose warping interface."""
from .parameters import NoseParameters
from .model import SPEC
from ..common.deformation import warp_regions


def warp_nose(image, region, parameters=None, **kwargs):
    return warp_regions(image, {'nose': region}, {'nose': parameters or NoseParameters()}, SPEC, **kwargs)
