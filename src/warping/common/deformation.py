"""Compact vector RBF deformation for nose, lips and paired ears."""
import numpy as np
from PIL import Image
from .model import validate_region, polygon_area
from .numerics import kernel, resample, smootherstep
from .geometry import polygon_distance


def warp_regions(image, regions, edits, spec, *, auto_limit=True, target_points=None):
    if not edits or not set(edits) <= set(regions):
        raise ValueError('Mindestens eine annotierte Region auswählen.')
    pixels = np.asarray(image.convert('RGB')); height, width = pixels.shape[:2]
    sources = {name: validate_region(region, spec, image.size) for name, region in regions.items()}
    parameters = {n: p if isinstance(p, spec.parameter_type) else spec.parameter_type(**p) for n, p in edits.items()}
    custom = target_points or {}
    if not set(custom) <= set(edits):
        raise ValueError('Zielpunkte gehören zu einer nicht ausgewählten Region.')
    targets, supports = {}, []
    for name, p in parameters.items():
        source = sources[name]
        target = spec.transform(regions[name], p, name)
        if name in custom:
            target = np.asarray(custom[name], dtype=float)
            if target.shape != source.shape or not np.isfinite(target).all():
                raise ValueError('Zielpunkte haben falsches Format.')
        targets[name] = target
        span = np.ptp(source, axis=0)
        radii = np.maximum(span*.95, span.max()*.4)*regions[name].get('support_scale', 1.)
        supports.append(((source.min(axis=0)+source.max(axis=0))/2, radii))
    left = max(0, int(np.floor(min(c[0]-r[0] for c, r in supports)))-2)
    right = min(width, int(np.ceil(max(c[0]+r[0] for c, r in supports)))+3)
    top = max(0, int(np.floor(min(c[1]-r[1] for c, r in supports)))-2)
    bottom = min(height, int(np.ceil(max(c[1]+r[1] for c, r in supports)))+3)
    if min(right-left, bottom-top) < 4:
        raise ValueError('Einflussbereich zu klein.')
    y, x = np.mgrid[top:bottom, left:right].astype(float)
    length_scale = max(max(r) for _, r in supports)*1.6

    def envelope(qx, qy):
        complement = np.ones(np.broadcast_shapes(np.shape(qx), np.shape(qy)))
        for center, radii in supports:
            radius = np.hypot((qx-center[0])/radii[0], (qy-center[1])/radii[1])
            complement *= 1-smootherstep((1-radius)/.45)
        border = np.minimum.reduce([qx, qy, width-1-qx, height-1-qy])
        value = (1-complement)*smootherstep(border/max(3., length_scale*.05))
        for name in set(regions)-set(edits):
            outline = sources[name][list(spec.outline)]
            value *= smootherstep(-polygon_distance(qx, qy, outline)/4.)
        # Optional polygons can explicitly protect neighboring facial features.
        for region in regions.values():
            for polygon in region.get('protected_polygons', []):
                poly = np.asarray(polygon, dtype=float)
                if poly.ndim != 2 or poly.shape[1] != 2 or len(poly) < 3 or not np.isfinite(poly).all():
                    raise ValueError('Ungültiges geschütztes Polygon.')
                value *= smootherstep(-polygon_distance(qx, qy, poly)/4.)
        return value

    grid_envelope = envelope(x, y)
    angles = np.linspace(0, 2*np.pi, 20, endpoint=False)
    circle = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    stationary = []
    for center, radii in supports:
        ring = center+circle*radii*.95
        stationary.extend(ring[(ring[:, 0] >= 0)&(ring[:, 0] < width)&(ring[:, 1] >= 0)&(ring[:, 1] < height)])
    for region in regions.values():
        stationary.extend(region.get('fixed_points', []))

    def build(strength):
        controls, desired, effective = [], [], {}
        for name, target in targets.items():
            source = sources[name]
            actual = source+(target-source)*strength
            try:
                validate_region(dict(regions[name], points=actual.tolist()), spec, image.size)
            except ValueError:
                return None
            if polygon_area(actual[list(spec.outline)])*polygon_area(source[list(spec.outline)]) <= 0:
                return None
            controls.extend(actual); desired.extend(source-actual)
            source_span = np.ptp(source, axis=0); actual_span = np.ptp(actual, axis=0)
            effective[name] = {'target_points': actual.tolist(),
                               'width_ratio': float(actual_span[0]/source_span[0]),
                               'height_ratio': float(actual_span[1]/source_span[1]),
                               'mean_landmark_motion_px': float(np.linalg.norm(actual-source, axis=1).mean())}
        controls.extend(stationary); desired.extend([[0., 0.]]*len(stationary))
        controls, desired = np.asarray(controls), np.asarray(desired)
        divisor = envelope(controls[:, 0], controls[:, 1])
        if np.any((divisor < 1e-5)&(np.linalg.norm(desired, axis=1) > 1e-4)):
            return None
        keep = divisor >= 1e-5
        nodes, unique = np.unique(controls[keep], axis=0, return_index=True)
        values = (desired[keep]/divisor[keep, None])[unique]
        if not len(nodes):
            return None
        for node in nodes:
            same = np.linalg.norm(controls-node, axis=1) < 1e-7
            if np.ptp(desired[same], axis=0).max() > 1e-4:
                return None
        if np.max(np.abs(desired)) < 1e-9:
            displacement = np.zeros((*x.shape, 2))
        else:
            matrix = kernel(np.linalg.norm(nodes[:, None]-nodes[None, :], axis=2)/length_scale)
            try:
                coefficients = np.linalg.solve(matrix, values)
            except np.linalg.LinAlgError:
                return None
            if not np.isfinite(coefficients).all():
                return None
            displacement = np.zeros((*x.shape, 2))
            for node, coefficient in zip(nodes, coefficients):
                displacement += kernel(np.hypot(x-node[0], y-node[1])/length_scale)[..., None]*coefficient
            displacement *= grid_envelope[..., None]
        sx, sy = x+displacement[..., 0], y+displacement[..., 1]
        uy, ux = np.gradient(displacement[..., 0]); vy, vx = np.gradient(displacement[..., 1])
        a, b, c, d = 1+ux, uy, vx, 1+vy
        determinant = a*d-b*c
        trace = a*a+b*b+c*c+d*d
        discriminant = np.sqrt(np.maximum(0, trace**2-4*determinant**2))
        low = np.sqrt(np.maximum(0, (trace-discriminant)/2))
        high = np.sqrt(np.maximum(0, (trace+discriminant)/2))
        safe = (np.isfinite(displacement).all() and determinant.min() >= .35
                and low.min() >= .5 and high.max() <= 2.
                and sx.min() >= 0 and sy.min() >= 0 and sx.max() <= width-1 and sy.max() <= height-1)
        return safe, displacement, sx, sy, effective, float(determinant.min()), float(low.min()), float(high.max())

    strength = 1.
    for attempt in range(20 if auto_limit else 1):
        data = build(strength)
        if data is not None and data[0]:
            break
        reduction = .85
        if data is not None:
            if data[5] < .35:
                reduction = min(reduction, .9*.65/max(1-data[5], 1e-9))
            if data[7] > 2:
                reduction = min(reduction, .9/max(data[7]-1, 1e-9))
        strength *= max(.2, reduction)
    else:
        raise ValueError('Verformung nicht schonend erreichbar. Stärke reduzieren oder Markierungen prüfen.')
    if strength < .1:
        raise ValueError('Weniger als 10% erreichbar; Markierungen oder Einflussbereich prüfen.')
    _, displacement, sx, sy, effective, det, low, high = data
    active = np.linalg.norm(displacement, axis=2) > 1e-7
    result = pixels.copy()
    if active.any():
        result[top:bottom, left:right][active] = resample(pixels, sx[active], sy[active])
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[top:bottom, left:right] = active*255
    metrics = {'feature': spec.key, 'method': 'compact_vector_rbf_cubic', 'motion_scale': strength,
               'fit_attempts': attempt+1, 'requested_parameters': {n: p.to_dict() for n, p in parameters.items()},
               'effective_geometry': effective, 'min_inverse_jacobian_determinant': det,
               'min_inverse_stretch': low, 'max_inverse_stretch': high,
               'outside_edit_mask_identical': bool(np.array_equal(result[mask==0], pixels[mask==0])),
               'changed_pixels': int(np.any(result != pixels, axis=2).sum()),
               'note': 'One sampling from the original. Raster safety checks, no 3D reconstruction.'}
    return Image.fromarray(result), Image.fromarray(mask), metrics
