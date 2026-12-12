"""Lip thickness relative to the existing inner lip boundaries."""
import numpy as np
from ..common.model import finish_transform


def target_shape(region, p, name):
    source = np.asarray(region['points'], dtype=float)
    target = source.copy()
    left, right = source[0], source[6]
    width = right[0]-left[0]; height = np.ptp(source[:, 1])
    center_x = (left[0]+right[0])/2
    t = np.clip((source[:, 0]-left[0])/width, 0, 1)
    center_y = (source[10, 1]+source[11, 1])/2
    gap = source[11, 1]-source[10, 1]
    if p.opening != 1 and gap < 1.5:
        raise ValueError('Kein sichtbarer Mundspalt markiert. Warping kann keine neue Mundinnenfläche erzeugen.')
    # Inner boundaries anchor the separate lip thickness, rather than scaling
    # the complete mouth and teeth together.
    upper_base = np.interp(t, [0, .5, 1], [left[1], source[10, 1], right[1]])
    lower_base = np.interp(t, [0, .5, 1], [left[1], source[11, 1], right[1]])
    upper = np.arange(1, 6); lower = np.arange(7, 10)
    side_fullness = 1+(p.left_fullness-1)*np.clip(1-2*t, 0, 1)+(p.right_fullness-1)*np.clip(2*t-1, 0, 1)
    central = np.sin(np.pi*t)**2
    upper_scale = p.thickness*p.upper_thickness*side_fullness*(1+(p.upper_center_fullness-1)*central)
    lower_scale = p.thickness*p.lower_thickness*side_fullness*(1+(p.lower_center_fullness-1)*central)
    target[upper, 1] = upper_base[upper]+(source[upper, 1]-upper_base[upper])*upper_scale[upper]
    target[lower, 1] = lower_base[lower]+(source[lower, 1]-lower_base[lower])*lower_scale[lower]
    gap_delta = gap*(p.opening-1)/2
    target[upper, 1] -= gap_delta*np.sin(np.pi*t[upper])
    target[lower, 1] += gap_delta*np.sin(np.pi*t[lower])
    target[10, 1] = center_y-gap*p.opening/2
    target[11, 1] = center_y+gap*p.opening/2
    target[[2, 3, 4], 1] -= p.cupid_lift*height
    target[[2, 4], 0] = center_x+(source[[2, 4], 0]-center_x)*p.cupid_width
    lift = ((p.corner_lift+p.left_lift)*(1-t)**3+(p.corner_lift+p.right_lift)*t**3)*width
    target[:, 1] -= lift
    target[:, 0] = center_x+(target[:, 0]-center_x)*p.width
    return finish_transform(source, target, p)
