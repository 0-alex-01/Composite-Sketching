"""2-D nose geometry; no claims about true 3-D projection."""
import numpy as np
from ..common.model import finish_transform


def target_shape(region, p, name):
    source = np.asarray(region['points'], dtype=float)
    target = source.copy()
    center_x = (source[6, 0]+source[7, 0])/2
    tip_x = source[4, 0]
    height = source[10, 1]-source[0, 1]
    target[:, 0] = center_x+(source[:, 0]-center_x)*p.width
    target[:, 1] = source[0, 1]+(source[:, 1]-source[0, 1])*p.height
    for indices, factor, origin in [([1, 2], p.bridge_width, center_x),
                                     ([6, 7], p.alar_width, center_x),
                                     ([3, 5], p.tip_width, tip_x),
                                     ([8, 9], p.nostril_spacing, center_x)]:
        origin = center_x+(origin-center_x)*p.width
        target[indices, 0] = origin+(target[indices, 0]-origin)*factor
    target[[3, 4, 5], 1] -= p.tip_lift*height
    target[[8, 9], 1] -= p.nostril_lift*height
    for wing, nostril, factor, lift in [(6, 8, p.left_alar_width, p.left_alar_lift),
                                        (7, 9, p.right_alar_width, p.right_alar_lift)]:
        target[[wing, nostril], 0] = center_x+(target[[wing, nostril], 0]-center_x)*factor
        target[[wing, nostril], 1] -= lift*height
    target[[3, 4, 5], 0] += p.tip_shift*(source[7, 0]-source[6, 0])
    return finish_transform(source, target, p)
