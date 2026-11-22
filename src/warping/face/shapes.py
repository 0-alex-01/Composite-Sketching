"""Explicit manual-contour target geometry."""
import numpy as np
from ..common.model import scale_shape, finish_transform

def target_shape(region, p, name):
    source = np.asarray(region['points'], dtype=float)
    target = scale_shape(source, p)
    cx = (source[0, 0]+source[6, 0])/2
    for indices, factor in [([1, 11], p.forehead_width), ([2, 10], p.temple_width),
                             ([3, 9], p.cheek_width), ([4, 8], p.jaw_width), ([5, 7], p.chin_width)]:
        target[indices, 0] = cx+(target[indices, 0]-cx)*factor
    target[1:6, 0] = cx+(target[1:6, 0]-cx)*p.left_width
    target[7:, 0] = cx+(target[7:, 0]-cx)*p.right_width
    target[[5, 6, 7], 1] += p.chin_length*np.ptp(source[:, 1])*np.array([.5, 1., .5])
    target[[5, 6, 7], 0] += p.chin_shift*np.ptp(source[:, 0])
    return finish_transform(source, target, p)
