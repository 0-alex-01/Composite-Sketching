"""Explicit manual-contour target geometry."""
import numpy as np
from ..common.model import scale_shape, finish_transform

def target_shape(region, p, name):
    source = np.asarray(region['points'], dtype=float)
    target = scale_shape(source, p)
    center_x = (source[0, 0]+source[6, 0])/2
    for indices, factor in [([0, 6], p.upper_width), ([2, 4], p.lower_width)]:
        target[indices, 0] = center_x+(target[indices, 0]-center_x)*factor
    width = np.ptp(source[:, 0])
    target[1, 0] -= p.curve*width
    target[5, 0] += p.curve*width
    return finish_transform(source, target, p)
