"""Compact inverse warp with an exactly protected circular iris region."""
import numpy as np
from PIL import Image


def smoothstep(value):
    value = np.clip(value, 0, 1)
    return value * value * (3 - 2 * value)


def warp_eye(image, points, *, shift_y=-3.0, shift_x=0.0):
    """Move outer corner; coordinates and distances refer to input-image pixels.

    The sampling map is defined in destination coordinates. At the destination
    corner it samples exactly the original corner. This is a local 2-D warp,
    not an anatomical eye model. Iris protection includes interpolation donors.
    """
    pixels = np.asarray(image.convert('RGB'))
    height, width = pixels.shape[:2]
    outer = np.asarray(points['outer_corner'], dtype=float)
    inner = np.asarray(points['inner_corner'], dtype=float)
    iris = np.asarray(points['iris_center'], dtype=float)
    radius = float(points['iris_radius'])
    support = float(points['support_radius'])
    anchors = (outer, inner, iris)
    if any(p.shape != (2,) or not np.isfinite(p).all() for p in anchors):
        raise ValueError('Alle Punkte müssen endliche [x, y]-Paare sein.')
    if any(not (0 <= p[0] < width and 0 <= p[1] < height) for p in anchors):
        raise ValueError('Punkte müssen innerhalb des EXIF-korrigierten Bildes liegen.')
    delta = np.array([shift_x, shift_y], dtype=float)
    if not np.isfinite([radius, support, *delta]).all() or radius <= 0 or support < 4:
        raise ValueError('Radien müssen positiv und endlich sein; Umgebung mindestens 4 Pixel.')
    if np.linalg.norm(delta) > support / 4:
        raise ValueError('Verschiebung zu groß: maximal ein Viertel des Umgebungsradius.')
    target = outer + delta
    if not (0 <= target[0] < width and 0 <= target[1] < height):
        raise ValueError('Zielpunkt liegt außerhalb des Bildes.')
    transition = max(2.0, radius * .3)
    # A guard ring prevents moved pixels from sampling into the protected iris.
    guard = radius + np.linalg.norm(delta) + 2
    inner_radius = max(2.0, radius * .25)
    if np.linalg.norm(target - iris) < guard + transition:
        raise ValueError('Zielwinkel zu nah an der geschützten Iris. Bewegung reduzieren oder Markierungen prüfen.')
    if np.linalg.norm(target - inner) < inner_radius + transition:
        raise ValueError('Zielwinkel zu nah am fixierten inneren Augenwinkel.')
    # Keep all image borders fixed as additional anchors.
    border_transition = max(2.0, np.linalg.norm(delta) + 2)
    if min(target[0], target[1], width-1-target[0], height-1-target[1]) < border_transition:
        raise ValueError('Zielwinkel zu nah am Bildrand.')
    # Process only the compact support, retaining original pixels elsewhere.
    x0 = max(0, int(np.floor(target[0] - support)) - 1)
    y0 = max(0, int(np.floor(target[1] - support)) - 1)
    x1 = min(width, int(np.ceil(target[0] + support)) + 2)
    y1 = min(height, int(np.ceil(target[1] + support)) + 2)
    y, x = np.mgrid[y0:y1, x0:x1].astype(float)
    distance = np.hypot(x-target[0], y-target[1])
    weight = (np.maximum(0, 1-(distance/support)**2))**3
    weight *= smoothstep((np.hypot(x-iris[0], y-iris[1])-guard)/transition)
    weight *= smoothstep((np.hypot(x-inner[0], y-inner[1])-inner_radius)/transition)
    border = np.minimum.reduce([x, y, width-1-x, height-1-y])
    weight *= smoothstep(border / border_transition)
    # det(I - delta outer grad(weight)); reject near-folds as well as folds.
    wy, wx = np.gradient(weight)
    determinant = 1 - delta[0]*wx - delta[1]*wy
    minimum = float(determinant.min())
    if minimum < .25:
        raise ValueError('Verformung zu stark (Jacobi-Determinante < 0.25). Verschiebung reduzieren.')
    sx = x-delta[0]*weight
    sy = y-delta[1]*weight
    if sx.min() < 0 or sy.min() < 0 or sx.max() > width-1 or sy.max() > height-1:
        raise ValueError('Verformung würde außerhalb des Bildes abtasten.')
    ix = np.floor(sx).astype(int); iy = np.floor(sy).astype(int)
    jx = np.minimum(ix+1, width-1); jy = np.minimum(iy+1, height-1)
    fx = (sx-ix)[..., None]; fy = (sy-iy)[..., None]
    sampled = ((1-fy)*((1-fx)*pixels[iy, ix]+fx*pixels[iy, jx])
               + fy*((1-fx)*pixels[jy, ix]+fx*pixels[jy, jx]))
    active = weight * np.linalg.norm(delta) > 1e-8
    result = pixels.copy()
    patch = result[y0:y1, x0:x1]
    patch[active] = np.clip(np.rint(sampled[active]), 0, 255).astype(np.uint8)
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[y0:y1, x0:x1] = active * 255
    yy, xx = np.ogrid[:height, :width]
    protected = (xx-iris[0])**2+(yy-iris[1])**2 <= radius**2
    return Image.fromarray(result), Image.fromarray(mask), {
        'outer_corner_target': target.tolist(),
        'min_inverse_jacobian_determinant': minimum,
        'iris_pixels_identical': bool(np.array_equal(result[protected], pixels[protected])),
        'outside_support_identical': bool(np.array_equal(result[mask == 0], pixels[mask == 0])),
        'changed_pixels': int(np.any(result != pixels, axis=2).sum()),
    }
