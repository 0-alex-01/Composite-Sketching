"""Public interface retaining the original baseline for comparisons."""
from .legacy import warp_eye as legacy_warp_eye
from .smooth import warp_eye as smooth_warp_eye


def warp_eye(image, points, *, shift_y=-3., shift_x=0., method='smooth'):
    if method == 'legacy':
        result, mask, metrics = legacy_warp_eye(image, points, shift_y=shift_y, shift_x=shift_x)
        metrics.update(method='legacy_bilinear', effective_shift=[shift_x, shift_y], motion_scale=1.)
        return result, mask, metrics
    if method != 'smooth':
        raise ValueError('Methode muss smooth oder legacy sein.')
    return smooth_warp_eye(image, points, shift_y=shift_y, shift_x=shift_x)
