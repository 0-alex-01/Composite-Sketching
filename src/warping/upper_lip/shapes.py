"""Use the shared mouth landmarks, preserving the other lip's control points."""
import numpy as np
from ..lips.parameters import LipParameters
from ..lips.shapes import target_shape as lip_target

def target_shape(region, p, name):
    target = lip_target(region, LipParameters(**p.to_dict()), name)
    source = np.asarray(region['points'], dtype=float)
    isolated = source.copy()
    indices = [1,2,3,4,5]
    isolated[indices] = target[indices]
    return isolated
