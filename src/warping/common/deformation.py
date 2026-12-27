"""Compact vector RBF deformation for nose, lips and paired ears."""
import numpy as np
from PIL import Image
from .model import validate_region, polygon_area
from .numerics import kernel, resample, smootherstep
from .geometry import polygon_distance
from .limiting import fit_strengths, support_radii, stationary_ring


def warp_regions(image, regions, edits, spec, *, auto_limit=True, target_points=None,
                 fit_grid_step=1, progress=None, field_callback=None):
    if type(fit_grid_step) is not int or not 1 <= fit_grid_step <= 8:
        raise ValueError('Prüfraster-Schritt muss zwischen 1 und 8 liegen.')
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
        center = (source.min(axis=0)+source.max(axis=0))/2
        radii = support_radii(source, target, center, radii)
        supports.append((center, radii))
    left = max(0, int(np.floor(min(c[0]-r[0] for c, r in supports)))-2)
    right = min(width, int(np.ceil(max(c[0]+r[0] for c, r in supports)))+3)
    top = max(0, int(np.floor(min(c[1]-r[1] for c, r in supports)))-2)
    bottom = min(height, int(np.ceil(max(c[1]+r[1] for c, r in supports)))+3)
    if min(right-left, bottom-top) < 4:
        raise ValueError('Einflussbereich zu klein.')
    y, x = np.mgrid[top:bottom, left:right].astype(float)
    length_scale = max(max(r) for _, r in supports)*1.6

    def protect(value, qx, qy, poly, fade=4.):
        # Beyond the 4px transition the multiplier is exactly one. Compute
        # polygon distances only nearby, without changing any protected pixel.
        near = ((qx >= poly[:, 0].min()-fade) & (qx <= poly[:, 0].max()+fade) &
                (qy >= poly[:, 1].min()-fade) & (qy <= poly[:, 1].max()+fade))
        if near.any():
            value[near] *= smootherstep(-polygon_distance(qx[near], qy[near], poly)/fade)

    def envelope(qx, qy):
        qx, qy = np.broadcast_arrays(qx, qy)
        complement = np.ones(np.broadcast_shapes(np.shape(qx), np.shape(qy)))
        for center, radii in supports:
            radius = np.hypot((qx-center[0])/radii[0], (qy-center[1])/radii[1])
            complement *= 1-smootherstep((1-radius)/.45)
        border = np.minimum.reduce([qx, qy, width-1-qx, height-1-qy])
        value = (1-complement)*smootherstep(border/max(3., length_scale*.05))
        for name in set(regions)-set(edits):
            outline = sources[name][list(spec.outline)]
            protect(value, qx, qy, outline)
        # Optional polygons can explicitly protect neighboring facial features.
        for region in regions.values():
            fade = region.get('protection_fade_px', 4.)
            if not isinstance(fade, (int,float)) or not np.isfinite(fade) or not 1 <= fade <= max(image.size):
                raise ValueError('Ungültige Übergangsbreite für den Pixelschutz.')
            for polygon in region.get('protected_polygons', []):
                poly = np.asarray(polygon, dtype=float)
                if poly.ndim != 2 or poly.shape[1] != 2 or len(poly) < 3 or not np.isfinite(poly).all():
                    raise ValueError('Ungültiges geschütztes Polygon.')
                protect(value, qx, qy, poly, fade)
        return value

    grid_envelope = envelope(x, y)
    # Pure whole-nose length has a known direction. Inverse sampling stretches
    # the nose and compresses the philtrum when shortening, and does the reverse
    # when lengthening. A generic RBF multiplied by a lip cutoff cannot express
    # that transition without an unnecessarily steep local derivative.
    nose_bridge = False
    if spec.key == 'nose' and set(parameters) == {'nose'} and not custom:
        neutral = spec.parameter_type().to_dict()
        p = parameters['nose'].to_dict()
        nose_bridge = (regions['nose'].get('protection_transition') == 'nose_to_lip_bridge_v1'
                       and len(regions['nose'].get('protected_polygons', [])) == 1
                       and not regions['nose'].get('fixed_points')
                       and p.get('height') != 1.
                       and all(p[k] == v for k,v in neutral.items() if k != 'height'))
    stationary = stationary_ring(supports, image.size).tolist()
    for region in regions.values():
        stationary.extend(region.get('fixed_points', []))

    probes = 0
    limiting = []
    def build(scales, *, step=1):
        nonlocal probes
        probes += 1
        if progress:progress(f'Verformungsgrenzen prüfen · Versuch {probes} · '+('volle Auflösung' if step == 1 else 'Suchraster'))
        gx, gy = x[::step, ::step], y[::step, ::step]
        controls, desired, effective = [], [], {}
        for name, target in targets.items():
            source = sources[name]
            actual = source+(target-source)*scales[name]
            try:
                validate_region(dict(regions[name], points=actual.tolist()), spec, image.size)
            except ValueError:
                return None
            if polygon_area(actual[list(spec.outline)])*polygon_area(source[list(spec.outline)]) <= 0:
                return None
            controls.extend(actual); desired.extend(source-actual)
            source_span = np.ptp(source, axis=0); actual_span = np.ptp(actual, axis=0)
            effective[name] = {'target_points': actual.tolist(), 'requested_target_points': target.tolist(),
                               'motion_scale': scales[name],
                               'requested_width_ratio': float(np.ptp(target[:, 0])/source_span[0]),
                               'requested_height_ratio': float(np.ptp(target[:, 1])/source_span[1]),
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
            displacement = np.zeros((*gx.shape, 2))
        else:
            matrix = kernel(np.linalg.norm(nodes[:, None]-nodes[None, :], axis=2)/length_scale)
            try:
                coefficients = np.linalg.solve(matrix, values)
            except np.linalg.LinAlgError:
                return None
            if not np.isfinite(coefficients).all():
                return None
            displacement = np.zeros((*gx.shape, 2))
            for node, coefficient in zip(nodes, coefficients):
                displacement += kernel(np.hypot(gx-node[0], gy-node[1])/length_scale)[..., None]*coefficient
            displacement *= grid_envelope[::step, ::step, None]
        if nose_bridge:
            source, actual = sources['nose'], effective['nose']['target_points']
            actual = np.asarray(actual)
            root_y, base_y = source[0,1], source[10,1]
            target_base = actual[10,1]
            lip_y = np.asarray(regions['nose']['protected_polygons'][0])[:,1].min()
            if not root_y < target_base < lip_y-2:
                return None
            delta = base_y-target_base
            t = np.clip((gy-target_base)/(lip_y-target_base), 0., 1.)
            below = delta*(1-t*t*(3-2*t))
            inside = delta*np.clip((gy-root_y)/(target_base-root_y),0.,1.)
            vertical = np.where(gy <= target_base, inside, below)
            center, radii = supports[0]
            inner = np.ptp(source[:,0])*.55
            horizontal = smootherstep((radii[0]-np.abs(gx-center[0]))/max(1.,radii[0]-inner))
            displacement = np.zeros((*gx.shape,2))
            displacement[...,1] = vertical*horizontal
        sx, sy = gx+displacement[..., 0], gy+displacement[..., 1]
        uy, ux = np.gradient(displacement[..., 0], step, step); vy, vx = np.gradient(displacement[..., 1], step, step)
        a, b, c, d = 1+ux, uy, vx, 1+vy
        determinant = a*d-b*c
        trace = a*a+b*b+c*c+d*d
        discriminant = np.sqrt(np.maximum(0, trace**2-4*determinant**2))
        low = np.sqrt(np.maximum(0, (trace-discriminant)/2))
        high = np.sqrt(np.maximum(0, (trace+discriminant)/2))
        # A margin during the cheap search reduces full-resolution retries.
        safe = (np.isfinite(displacement).all() and determinant.min() >= (.37 if step > 1 else .35)
                and low.min() >= (.53 if step > 1 else .5) and high.max() <= (1.95 if step > 1 else 2.)
                and sx.min() >= 0 and sy.min() >= 0 and sx.max() <= width-1 and sy.max() <= height-1)
        if not safe and len(limiting)<12:
            reason='inverse_compression' if low.min()<.5 else 'inverse_expansion' if high.max()>2 else 'jacobian_or_image_boundary'
            iy,ix=np.unravel_index(np.argmin(low) if reason=='inverse_compression' else np.argmax(high),low.shape)
            limiting.append(dict(reason=reason,location_xy=[left+int(ix)*step,top+int(iy)*step],
                                 min_stretch=float(low.min()),max_stretch=float(high.max()),
                                 min_determinant=float(determinant.min()),scales=dict(scales),grid_step=step))
        return safe, displacement, sx, sy, effective, float(determinant.min()), float(low.min()), float(high.max())

    # Search on a sparse grid, then ALWAYS verify the selected field at every
    # pixel. On disagreement fall back to the original full-resolution search.
    step = min(fit_grid_step, max(1, min(x.shape)//3)) if auto_limit else 1
    try:
        data, scales, _ = fit_strengths(lambda scales: build(scales, step=step), parameters, auto_limit=auto_limit,
                                     distortion_indices=(5, 6, 7))
    except ValueError:
        if step == 1:raise
        data, scales, _ = fit_strengths(build, parameters, auto_limit=auto_limit,distortion_indices=(5, 6, 7))
        step = 1
    if step > 1:
        # A sparse grid can miss a steep 4px protection boundary. Correct
        # against the measured FULL field rather than repeating an entire
        # strength search at full resolution for every bisection step.
        for _ in range(8):
            data = build(scales)
            if data is not None and data[0]:
                break
            reduction = .8
            if data is not None:
                det, low, high = (data[i] for i in (5, 6, 7))
                if det < .35:reduction = min(reduction, .9*.65/max(1-det, 1e-9))
                if low < .5:reduction = min(reduction, .9*.5/max(1-low, 1e-9))
                if high > 2:reduction = min(reduction, .9/max(high-1, 1e-9))
            candidate = {name:scale*max(.2,reduction) for name,scale in scales.items()}
            if min(candidate.values()) < .1:break
            scales = candidate
        if data is None or not data[0]:
            data, scales, _ = fit_strengths(build, parameters, auto_limit=auto_limit,
                                          distortion_indices=(5, 6, 7))
    strength = min(scales.values())
    _, displacement, sx, sy, effective, det, low, high = data
    if field_callback is not None:
        field_callback((left, top, right, bottom), sx.copy(), sy.copy())
    active = np.linalg.norm(displacement, axis=2) > 1e-7
    result = pixels.copy()
    if progress:progress('Sicheres Verformungsfeld auf Bild anwenden')
    if active.any():
        result[top:bottom, left:right][active] = resample(pixels, sx[active], sy[active])
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[top:bottom, left:right] = active*255
    metrics = {'feature': spec.key, 'method': 'nose_vertical_philtrum_bridge_cubic' if nose_bridge else 'compact_vector_rbf_cubic', 'motion_scale': strength,
               'region_motion_scales': scales, 'solver_version': 3 if step > 1 else 2,
               'fit_attempts': probes, 'fit_grid_step': step, 'full_resolution_verified': True,
               'protection_fade_px': {name: region.get('protection_fade_px', 4.) for name,region in regions.items()},
               'limiting_probes':limiting,
               'transition_policy':'vertical_cubic_nose_to_lip' if nose_bridge else 'quintic_polygon_distance',
               'requested_parameters': {n: p.to_dict() for n, p in parameters.items()},
               'effective_geometry': effective, 'min_inverse_jacobian_determinant': det,
               'min_inverse_stretch': low, 'max_inverse_stretch': high,
               'outside_edit_mask_identical': bool(np.array_equal(result[mask==0], pixels[mask==0])),
               'changed_pixels': int(np.any(result != pixels, axis=2).sum()),
               'note': 'One sampling from the original. Raster safety checks, no 3D reconstruction.'}
    return Image.fromarray(result), Image.fromarray(mask), metrics
