"""Explicit manual-contour target geometry."""
import numpy as np
from ..common.model import finish_transform

def target_shape(region, p, name):
    source = np.asarray(region['points'], dtype=float)
    target = source.copy()
    inner = (source[0]+source[7])/2
    outer = (source[3]+source[4])/2
    axis = (outer-inner)/np.linalg.norm(outer-inner)
    length = np.linalg.norm(outer-inner)
    up = np.array([axis[1], -axis[0]])
    if up[1] > 0:
        up = -up
    center = (inner+outer)/2
    # Separate the centerline (arch/placement) from thickness. Scaling image Y
    # used to change both and made thickening a bent brow move its whole arch.
    for a, b, factor in [(0, 7, p.inner_thickness), (1, 6, p.inner_thickness),
                          (2, 5, p.tail_thickness), (3, 4, p.tail_thickness)]:
        mid = (source[a]+source[b])/2
        t = float(np.clip((mid-inner)@axis/length, 0, 1))
        u, v = (mid-center)@axis, (mid-center)@up
        lift = p.arch*np.sin(np.pi*t)+p.inner_lift*(1-t)**2+p.outer_lift*t**2
        # Smoothly move internal stations instead of pulling just one sharp kink.
        u = u*p.size*p.width+p.arch_position*length*np.sin(np.pi*t)
        v = v*p.size+lift*length
        new_mid = center+u*axis+v*up
        offset = source[[a, b]]-mid
        target[[a, b]] = (new_mid+(offset@axis)[:, None]*p.size*p.width*axis
                         +(offset@up)[:, None]*p.size*p.height*factor*up)
    return finish_transform(source, target, p)
