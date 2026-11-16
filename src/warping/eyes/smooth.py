"""Compact C2 RBF inverse deformation with one-pass cubic resampling."""
import numpy as np
from PIL import Image


from ..common.numerics import smootherstep, kernel, cubic, resample


def warp_eye(image, points, *, shift_y=-3., shift_x=0.):
    pixels = np.asarray(image.convert('RGB'))
    height, width = pixels.shape[:2]
    outer, inner, iris = [np.asarray(points[k], dtype=float)
                          for k in ('outer_corner', 'inner_corner', 'iris_center')]
    radius, support = float(points['iris_radius']), float(points['support_radius'])
    requested = np.array([shift_x, shift_y], dtype=float)
    if any(p.shape != (2,) or not np.isfinite(p).all() for p in (outer, inner, iris)):
        raise ValueError('Punkte müssen endliche [x, y]-Paare sein.')
    if any(not (0 <= p[0] < width and 0 <= p[1] < height) for p in (outer, inner, iris)):
        raise ValueError('Punkte müssen innerhalb des Bildes liegen.')
    if not np.isfinite([radius, support, *requested]).all() or radius <= 0 or support < 8:
        raise ValueError('Endliche Parameter, Irisradius > 0 und Umgebungsradius >= 8 nötig.')
    if np.linalg.norm(outer-iris) <= radius+3:
        raise ValueError('Äußerer Winkel liegt zu nah an der geschützten Iris.')
    if np.linalg.norm(outer-inner) < 6:
        raise ValueError('Augenwinkel liegen zu nah zusammen.')
    if np.linalg.norm(requested) > support/2:
        raise ValueError('Bewegung größer als halber Einflussradius. Kleinere Änderung verwenden.')
    transition = max(4., radius*.8, support*.25)
    inner_radius = max(2., radius*.2)
    border_width = max(4., support*.2)
    angles = np.linspace(0, 2*np.pi, 16, endpoint=False)
    circle = np.stack([np.cos(angles), np.sin(angles)], axis=1)

    def build(delta):
        target = outer+delta
        if not (2 <= target[0] < width-2 and 2 <= target[1] < height-2):
            return None
        if np.linalg.norm(target-iris) <= radius+3:
            return None
        # Interpolate one moving handle and stationary boundary/inner anchors.
        # A continuous gate, rather than isolated anchors, fixes the whole iris.
        anchors = np.unique(np.concatenate([target[None], inner[None],
                           target+support*circle, inner+inner_radius*circle[::4]]), axis=0)
        moving = int(np.argmin(np.linalg.norm(anchors-target, axis=1)))
        length = support*1.5
        matrix = kernel(np.linalg.norm(anchors[:, None]-anchors[None, :], axis=2)/length)
        values = np.zeros(len(anchors)); values[moving] = 1
        try:
            coefficients = np.linalg.solve(matrix, values)
        except np.linalg.LinAlgError:
            raise ValueError('Fixpunkte nicht eindeutig. Andere Markierungen wählen.') from None

        def gate(x, y):
            radial = np.hypot(x-target[0], y-target[1])/support
            envelope = np.maximum(0, 1-radial**2)**3
            protect = smootherstep((np.hypot(x-iris[0], y-iris[1])-radius)/transition)
            protect *= smootherstep((np.hypot(x-inner[0], y-inner[1])-inner_radius)/transition)
            border = np.minimum.reduce([x, y, width-1-x, height-1-y])
            return envelope*protect*smootherstep(border/border_width)

        normalization = float(gate(np.array(target[0]), np.array(target[1])))
        if normalization < .05:
            return None
        x0 = max(0, int(np.floor(target[0]-support))-2)
        x1 = min(width, int(np.ceil(target[0]+support))+3)
        y0 = max(0, int(np.floor(target[1]-support))-2)
        y1 = min(height, int(np.ceil(target[1]+support))+3)
        y, x = np.mgrid[y0:y1, x0:x1].astype(float)
        field = np.zeros_like(x)
        for anchor, coefficient in zip(anchors, coefficients):
            field += coefficient*kernel(np.hypot(x-anchor[0], y-anchor[1])/length)
        field *= gate(x, y)/normalization
        wy, wx = np.gradient(field)
        a = 1-delta[0]*wx; b = -delta[0]*wy
        c = -delta[1]*wx; d = 1-delta[1]*wy
        determinant = a*d-b*c
        trace = a*a+b*b+c*c+d*d
        disc = np.sqrt(np.maximum(0, trace**2-4*determinant**2))
        min_stretch = np.sqrt(np.maximum(0, (trace-disc)/2))
        max_stretch = np.sqrt(np.maximum(0, (trace+disc)/2))
        sx, sy = x-delta[0]*field, y-delta[1]*field
        valid = (determinant.min() >= .4 and min_stretch.min() >= .55
                 and max_stretch.max() <= 1.8 and sx.min() >= 0 and sy.min() >= 0
                 and sx.max() <= width-1 and sy.max() <= height-1)
        return (valid, (x0, x1, y0, y1), field, sx, sy,
                float(determinant.min()), float(min_stretch.min()), float(max_stretch.max()))

    scale = 1.
    for attempt in range(24):
        delta = requested*scale
        data = build(delta)
        if data is not None and data[0]:
            break
        scale *= .85
    else:
        raise ValueError('Keine schonende Verformung möglich. Fixpunkte oder Einflussradius prüfen.')
    if np.linalg.norm(requested) > 0 and scale < .1:
        raise ValueError('Schutzregionen lassen kaum Bewegung zu. Markierungen prüfen.')
    _, (x0, x1, y0, y1), field, sx, sy, det, low, high = data
    active = np.abs(field)*np.linalg.norm(delta) > 1e-7
    result = pixels.copy()
    if active.any():
        result[y0:y1, x0:x1][active] = resample(pixels, sx[active], sy[active])
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[y0:y1, x0:x1] = active*255
    yy, xx = np.ogrid[:height, :width]
    iris_mask = (xx-iris[0])**2+(yy-iris[1])**2 <= radius**2
    return Image.fromarray(result), Image.fromarray(mask), {
        'method': 'c2_rbf_inverse_warp_keys_cubic',
        'requested_shift': requested.tolist(), 'effective_shift': delta.tolist(),
        'motion_scale': scale, 'outer_corner_target': (outer+delta).tolist(),
        'min_inverse_jacobian_determinant': det,
        'min_inverse_stretch': low, 'max_inverse_stretch': high,
        'iris_pixels_identical': bool(np.array_equal(result[iris_mask], pixels[iris_mask])),
        'outside_support_identical': bool(np.array_equal(result[mask==0], pixels[mask==0])),
        'changed_pixels': int(np.any(result != pixels, axis=2).sum()),
    }
