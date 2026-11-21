"""Gesichtskontur: manually annotated local warping."""
from .parameters import FaceParameters
from .model import SPEC
from ..common.deformation import warp_regions

def warp_face(image, region, parameters=None, **kwargs):
    return warp_regions(image, {'face': region}, {'face': parameters if parameters is not None else FaceParameters()}, SPEC, **kwargs)
