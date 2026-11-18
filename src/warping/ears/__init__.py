"""Paired ear warping interface."""
from .parameters import EarParameters
from .model import SPEC
from ..common.deformation import warp_regions


def warp_ears(image, regions, edits, **kwargs):
    return warp_regions(image, regions, edits, SPEC, **kwargs)
