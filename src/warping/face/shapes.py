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
    width, height = np.ptp(source, axis=0)
    # Local silhouette controls, separate from a uniform width adjustment.
    # Angularity emphasizes the mandibular corners and straightens the lower
    # side segment. Its inverse rounds those corners; this is explicitly 2D.
    target[[4, 8], 0] += np.array([-1., 1.])*width*p.jaw_angularity
    target[[4, 8], 1] += height*p.jaw_angularity*.35
    target[[5, 7], 0] += np.array([-1., 1.])*width*p.jaw_angularity*.25
    # A rounder chin broadens the two flanks and raises the apex relative to
    # them. A pointed chin narrows the flanks and lowers the apex.
    target[[5, 7], 0] += np.array([-1., 1.])*width*p.chin_roundness
    target[6, 1] -= height*p.chin_roundness*.6
    # Lower the two chin flanks towards the apex for a squarer bottom contour.
    # Jaw corners, chin width and apex position stay fixed for this control.
    target[[5, 7], 1] += height*p.chin_angularity
    target[[3, 9], 0] += np.array([-1., 1.])*width*p.cheekbone_definition
    target[[3, 9], 1] -= height*p.cheekbone_definition*.5
    # The caller supplies an actual segmented hair/skin interface for this
    # operation. Moving its three controls changes visible forehead height.
    target[[0, 1, 11], 1] -= height*p.forehead_height*np.array([1., .8, .8])
    return finish_transform(source, target, p)
