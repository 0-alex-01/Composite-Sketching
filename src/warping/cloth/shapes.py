"""Explicit manual-contour target geometry."""
import numpy as np
from ..common.model import scale_shape, finish_transform

def target_shape(region, p, name):
    source = np.asarray(region['points'], dtype=float)
    target = scale_shape(source, p)
    cx = (source[5, 0]+source[7, 0])/2
    target[[5, 6, 7], 0] = cx+(target[[5, 6, 7], 0]-cx)*p.collar_width
    target[6, 1] += p.collar_depth*np.ptp(source[:, 1])
    target[[0, 7], 1] -= p.left_lift*np.ptp(source[:, 0])
    target[[4, 5], 1] -= p.right_lift*np.ptp(source[:, 0])
    return finish_transform(source, target, p)
