"""Ear outline and lobe warping in image coordinates."""
import numpy as np
from ..common.model import finish_transform


def target_shape(region, p, name):
    source = np.asarray(region['points'], dtype=float)
    target = source.copy()
    root = (source[6]+source[7])/2
    center = (source.min(axis=0)+source.max(axis=0))/2
    side = -1 if name == 'image-left' else 1
    target[:, 0] = root[0]+(source[:, 0]-root[0])*p.width
    target[:, 1] = center[1]+(source[:, 1]-center[1])*p.height
    target = center+(target-center)*p.size
    target[[0, 1], 0] = root[0]+(target[[0, 1], 0]-root[0])*p.upper_width
    lobe_origin = target[5].copy()
    target[[3, 4], :] = lobe_origin+(target[[3, 4], :]-lobe_origin)*p.lobe_size
    target[[3, 4], 1] = lobe_origin[1]+(target[[3, 4], 1]-lobe_origin[1])*p.lobe_length
    weights = np.array([.6, 1, 1, .8, .4, 0, 0, 0])
    target[:, 0] += side*p.protrusion*np.ptp(source[:, 0])*weights
    target[:, 0] += side*p.spacing
    target[[0, 1], 1] = center[1]+(target[[0, 1], 1]-center[1])*p.upper_height
    target[[3, 4], 0] += side*p.lobe_shift*np.ptp(source[:, 0])
    if abs(p.spacing) > np.ptp(source[:, 1])*.4:
        raise ValueError('Ohrabstand-Änderung zu groß.')
    return finish_transform(source, target, p)
