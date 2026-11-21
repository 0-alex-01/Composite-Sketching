"""Explicit manual-contour target geometry."""
import numpy as np
from ..common.model import scale_shape, finish_transform

def target_shape(region, p, name):
    source = np.asarray(region['points'], dtype=float)
    target = scale_shape(source, p)
    inner = (source[0]+source[7])/2
    outer = (source[3]+source[4])/2
    axis = (outer-inner)/np.linalg.norm(outer-inner)
    length = np.linalg.norm(outer-inner)
    up = np.array([axis[1], -axis[0]])
    if up[1] > 0:
        up = -up
    t = np.clip((source-inner)@axis/length, 0, 1)
    lift = p.arch*np.sin(np.pi*t)+p.inner_lift*(1-t)**2+p.outer_lift*t**2
    target += lift[:, None]*length*up
    target[[2, 5]] += p.arch_position*length*axis
    for a, b, factor in [(0, 7, p.inner_thickness), (1, 6, p.inner_thickness),
                          (2, 5, p.tail_thickness), (3, 4, p.tail_thickness)]:
        mid = (target[a]+target[b])/2
        target[[a, b]] = mid+(target[[a, b]]-mid)*factor
    return finish_transform(source, target, p)
