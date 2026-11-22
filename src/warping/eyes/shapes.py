"""Map eight eyelid landmarks to a target contour in anatomical coordinates."""
import numpy as np
from .parameters import EyeParameters


def target_shape(eye, parameters):
    p = parameters if isinstance(parameters, EyeParameters) else EyeParameters(**parameters)
    source = np.asarray(eye['contour'], dtype=float)
    center = (source[0]+source[4])/2
    length = np.linalg.norm(source[4]-source[0])
    axis = (source[4]-source[0])/length
    up = np.array([axis[1], -axis[0]])
    if up[1] > 0:
        up = -up
    for value in (p.shift_x, p.shift_y, p.spacing):
        if abs(value) > length*.4:
            raise ValueError('Positionsänderung auf 40% der Augenbreite begrenzt.')
    if np.hypot(p.gaze_x, p.gaze_y) > eye['iris_radius']*.5:
        raise ValueError('Blickverschiebung auf halben Irisradius begrenzt.')
    a = np.deg2rad(p.tilt_deg)
    direction = np.cos(a)*axis+np.sin(a)*up
    vertical = -np.sin(a)*axis+np.cos(a)*up
    local = np.stack([(source-center)@axis, (source-center)@up], axis=1)
    t = np.clip(local[:, 0]/length+.5, 0, 1)
    target_u = local[:, 0]*p.width
    target_v = local[:, 1]*p.opening
    target_v[1:4] *= p.upper_lid
    target_v[5:8] *= p.lower_lid
    target_v[1:4] += p.upper_curve*length*np.sin(np.pi*t[1:4])
    target_v[5:8] += p.lower_curve*length*np.sin(np.pi*t[5:8])
    target_v += length*((1-t)*p.inner_lift+t*p.outer_lift)
    translation = np.array([p.shift_x+np.sign(axis[0])*p.spacing, p.shift_y])
    target = center+p.size*(target_u[:, None]*direction+target_v[:, None]*vertical)+translation
    iris = np.asarray(eye['iris_center'], dtype=float)
    if p.iris_mode == 'follow':
        offset = iris-center
        iris_target = (center+p.size*((offset@axis)*p.width*direction+(offset@up)*vertical)
                       + translation+[p.gaze_x, p.gaze_y])
    else:
        iris_target = iris.copy()
    return target, iris_target, p.iris_scale
