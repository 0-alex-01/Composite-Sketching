"""Augenbrauen: manually annotated local warping."""
from .parameters import BrowParameters
from .model import SPEC
from ..common.deformation import warp_regions

def warp_eyebrows(image, regions, parameters=None, **kwargs):
    regions = dict(regions)
    edits = parameters if parameters is not None else {name: BrowParameters() for name in regions}
    return warp_regions(image, regions, edits, SPEC, **kwargs)
