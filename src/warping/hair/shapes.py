"""Explicit manual-contour target geometry."""
import numpy as np
from ..common.model import scale_shape, finish_transform

def target_shape(region, p, name):
    source = np.asarray(region['points'], dtype=float)
    target = scale_shape(source, p)
    cx = (source[0, 0]+source[6, 0])/2
    target[[0, 1, 2], 0] = cx+(target[[0, 1, 2], 0]-cx)*p.left_volume
    target[[4, 5, 6], 0] = cx+(target[[4, 5, 6], 0]-cx)*p.right_volume
    base = (target[0, 1]+target[6, 1])/2
    target[[2, 3, 4], 1] = base+(target[[2, 3, 4], 1]-base)*p.top_height
    height = np.ptp(source[:, 1])
    target[7:12, 1] -= p.hairline_lift*height
    target[[8, 9, 10], 1] -= p.hairline_curve*height*np.array([.5, 1., .5])
    return finish_transform(source, target, p)
