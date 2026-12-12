"""Joint multi-eye contour fitting and one final resampling of the original."""
import numpy as np
from PIL import Image

from .landmarks import validate_eye
from .parameters import EyeParameters
from .shapes import target_shape
from ..common.numerics import kernel, resample, smootherstep


from ..common.geometry import polygon_distance
from ..common.limiting import fit_strengths, support_radii, stationary_ring


def warp_eyes(image, eyes, edits, *, target_contours=None, auto_limit=True, field_callback=None):
    """Each edit is absolute relative to the original; all eyes sampled once.

    Iris protection applies to the visible iris core shared by source and target
    apertures. Eyelid/occlusion boundaries remain deformable. No new tissue or
    sclera is synthesized. Safety bounds are raster-based conservative checks.
    """
    if not edits or not set(edits) <= set(eyes):
        raise ValueError('Mindestens ein annotiertes Auge zur Bearbeitung auswählen.')
    pixels = np.asarray(image.convert('RGB'))
    height, width = pixels.shape[:2]
    for eye in eyes.values():
        validate_eye(eye, image.size)
    parameters = {name: p if isinstance(p, EyeParameters) else EyeParameters(**p) for name, p in edits.items()}
    target_contours = target_contours or {}
    if not set(target_contours) <= set(edits):
        raise ValueError('Zielkonturen müssen zu bearbeiteten Augen gehören.')
    descriptions, supports = {}, []
    for name, p in parameters.items():
        eye = eyes[name]
        source = np.asarray(eye['contour'], dtype=float)
        target, iris_target, iris_scale = target_shape(eye, p)
        if name in target_contours:
            target = np.asarray(target_contours[name], dtype=float)
            if target.shape != source.shape or not np.isfinite(target).all():
                raise ValueError('Explizite Zielkontur benötigt acht endliche [x,y]-Paare.')
        center = (source[0]+source[4])/2
        length = np.linalg.norm(source[4]-source[0])
        aperture_height = np.ptp(source[:, 1])
        support_scale = eye.get('support_scale', 1.)
        radii = np.array([length*1.1, max(length*.7, aperture_height*1.8)])*support_scale
        radii = support_radii(source, target, center, radii)
        supports.append((center, radii))
        descriptions[name] = (source, target, np.asarray(eye['iris_center'], dtype=float),
                              iris_target, iris_scale, p.iris_mode)
    left = max(0, int(np.floor(min(c[0]-r[0] for c, r in supports)))-2)
    right = min(width, int(np.ceil(max(c[0]+r[0] for c, r in supports)))+3)
    top = max(0, int(np.floor(min(c[1]-r[1] for c, r in supports)))-2)
    bottom = min(height, int(np.ceil(max(c[1]+r[1] for c, r in supports)))+3)
    if right-left < 4 or bottom-top < 4:
        raise ValueError('Ungültiger Einflussbereich.')
    y, x = np.mgrid[top:bottom, left:right].astype(float)
    length_scale = max(np.max(r) for _, r in supports)*1.6

    def envelope(qx, qy):
        complement = np.ones(np.broadcast_shapes(np.shape(qx), np.shape(qy)))
        for center, radii in supports:
            r2 = ((qx-center[0])/radii[0])**2+((qy-center[1])/radii[1])**2
            # Keep the actual eye in a flat interior. The old power envelope
            # already attenuated the lid handles, amplifying their fitted RBF
            # coefficients and forcing the limiter to discard most of a change.
            fade = smootherstep((1-np.sqrt(r2))/.45)
            complement *= 1-fade
        border = np.minimum.reduce([qx, qy, width-1-qx, height-1-qy])
        return (1-complement)*smootherstep(border/max(3., length_scale*.05))

    grid_envelope = envelope(x, y)

    def build(scales):
        controls, desired, details, effective = [], [], [], {}
        for name, (source, target, iris, iris_target, iris_scale, mode) in descriptions.items():
            strength = scales[name]
            target = source+(target-source)*strength
            iris_target = iris+(iris_target-iris)*strength
            iris_scale = 1+(iris_scale-1)*strength
            # Validate topology before fitting. Aperture inversion is never accepted.
            try:
                validate_eye(dict(eyes[name], contour=target.tolist(), iris_center=iris_target.tolist(),
                                  iris_radius=eyes[name]['iris_radius']*iris_scale), image.size)
            except ValueError:
                return None
            controls.extend(target); desired.extend(source-target)
            rotation = (-np.sign(source[4, 0]-source[0, 0])
                        *np.deg2rad(parameters[name].tilt_deg)*strength) if mode == 'follow' else 0.
            details.append((name, source, target, iris, iris_target, iris_scale, mode, rotation))
            original_axis = source[4]-source[0]
            original_axis /= np.linalg.norm(original_axis)
            up = np.array([original_axis[1], -original_axis[0]])
            if up[1] > 0:
                up = -up
            new_axis = target[4]-target[0]
            measured_tilt = float(np.rad2deg(np.arctan2(new_axis@up, new_axis@original_axis)))
            normal = np.array([new_axis[1], -new_axis[0]])/np.linalg.norm(new_axis)
            source_height = np.ptp(source@up)
            opening_ratio = float(np.ptp(target@normal)/source_height)
            requested = descriptions[name][1]
            requested_axis = requested[4]-requested[0]
            requested_length = np.linalg.norm(requested_axis)
            requested_normal = (np.array([requested_axis[1], -requested_axis[0]])/requested_length
                                if requested_length > 1e-9 else up)
            effective[name] = {'target_contour': target.tolist(), 'requested_target_contour': requested.tolist(),
                               'motion_scale': strength,
                               'requested_width_ratio': float(np.linalg.norm(requested_axis)/np.linalg.norm(source[4]-source[0])),
                               'requested_opening_ratio': float(np.ptp(requested@requested_normal)/source_height),
                               'iris_center': iris_target.tolist(),
                               'iris_scale': iris_scale, 'iris_mode': mode,
                               'iris_rotation_deg': float(np.rad2deg(rotation)),
                               'measured_tilt_change_deg': measured_tilt,
                               'measured_opening_ratio': opening_ratio,
                               'measured_width_ratio': float(np.linalg.norm(new_axis)/np.linalg.norm(source[4]-source[0]))}
        for eye in eyes.values():
            fixed = eye.get('fixed_points', [])
            controls.extend(fixed); desired.extend([[0., 0.]]*len(fixed))
        ring = stationary_ring(supports, image.size)
        controls.extend(ring); desired.extend([[0., 0.]]*len(ring))
        controls, desired = np.asarray(controls), np.asarray(desired)

        def protect(qx, qy, known_envelope=None):
            shape = np.broadcast_shapes(np.shape(qx), np.shape(qy))
            gate = np.ones(shape); base = np.zeros((*shape, 2))
            core_masks = {}
            for name, source, target, iris, iris_target, iris_scale, mode, rotation in details:
                if mode == 'free':
                    continue
                # Carry the iris rigidly with eye rotation; never stretch it with
                # width/opening. This avoids twisting the lids around a fixed globe.
                dx, dy = qx-iris_target[0], qy-iris_target[1]
                sample_x = iris[0]+(np.cos(rotation)*dx+np.sin(rotation)*dy)/iris_scale
                sample_y = iris[1]+(-np.sin(rotation)*dx+np.cos(rotation)*dy)/iris_scale
                radius = eyes[name]['iris_radius']*iris_scale
                radial = np.hypot(qx-iris_target[0], qy-iris_target[1])
                radial_weight = 1-smootherstep((radial-radius)/max(3., radius*.3))
                # A broad occlusion transition lets the lid move with adjacent
                # tissue instead of forcing its full displacement into 2–3 pixels.
                transition = max(3., radius*.55)
                visible = smootherstep(polygon_distance(qx, qy, target)/transition)
                visible *= smootherstep(polygon_distance(sample_x, sample_y, source)/transition)
                weight = radial_weight*visible
                # Ensure a protected iris never extends beyond compact support.
                area_envelope = envelope(qx, qy) if known_envelope is None else known_envelope
                weight *= smootherstep(area_envelope/.15)
                base[..., 0] += weight*(sample_x-qx)
                base[..., 1] += weight*(sample_y-qy)
                gate *= 1-weight
                core_masks[name] = weight >= 1-1e-10
            for name in set(eyes)-set(edits):
                # Unselected eyes, including eyelid boundaries, are fixed areas.
                distance = polygon_distance(qx, qy, np.asarray(eyes[name]['contour']))
                gate *= smootherstep(-distance/4.)
            return gate, base, core_masks

        control_envelope = envelope(controls[:, 0], controls[:, 1])
        control_gate, control_base, _ = protect(controls[:, 0], controls[:, 1], control_envelope)
        divisor = control_envelope*control_gate
        residual = desired-control_base
        if np.any((divisor < 1e-5)&(np.linalg.norm(residual, axis=1) > 1e-4)):
            return None
        keep = divisor >= 1e-5
        nodes = controls[keep]
        values = residual[keep]/divisor[keep, None]
        nodes, unique = np.unique(nodes, axis=0, return_index=True)
        # Conflicting coincident handles must not silently discard constraints.
        for node in nodes:
            same = np.linalg.norm(controls-node, axis=1) < 1e-7
            if np.ptp(desired[same], axis=0).max() > 1e-4:
                return None
        values = values[unique]
        if not len(nodes):
            return None
        matrix = kernel(np.linalg.norm(nodes[:, None]-nodes[None, :], axis=2)/length_scale)
        try:
            coefficients = np.linalg.solve(matrix, values)
        except np.linalg.LinAlgError:
            return None
        if not np.isfinite(coefficients).all():
            return None
        gate, base, core = protect(x, y, grid_envelope)
        displacement = np.zeros((*x.shape, 2))
        for node, coefficient in zip(nodes, coefficients):
            displacement += kernel(np.hypot(x-node[0], y-node[1])/length_scale)[..., None]*coefficient
        displacement = displacement*(grid_envelope*gate)[..., None]+base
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
        return safe, displacement, sx, sy, core, effective, float(determinant.min()), float(low.min()), float(high.max())

    data, scales, attempts = fit_strengths(build, parameters, auto_limit=auto_limit,
                                         distortion_indices=(6, 7, 8))
    strength = min(scales.values())
    _, displacement, sx, sy, core, effective, determinant, low, high = data
    if field_callback is not None:
        field_callback((left,top,right,bottom),sx.copy(),sy.copy())
    active = np.linalg.norm(displacement, axis=2) > 1e-7
    result = pixels.copy()
    if active.any():
        result[top:bottom, left:right][active] = resample(pixels, sx[active], sy[active])
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[top:bottom, left:right] = active*255
    core_stats = {}
    for name, selected in core.items():
        count = int(selected.sum())
        source_patch = pixels[top:bottom, left:right]
        output_patch = result[top:bottom, left:right]
        fixed = effective[name]['iris_mode'] == 'fixed' or (
            np.allclose(effective[name]['iris_center'], eyes[name]['iris_center'])
            and effective[name]['iris_scale'] == 1 and effective[name]['iris_rotation_deg'] == 0)
        core_stats[name] = {'protected_core_pixels': count,
                            'identical_at_same_coordinates': bool(np.array_equal(source_patch[selected], output_patch[selected])) if fixed else None}
    metrics = {'method': 'joint_contour_rbf_cubic', 'motion_scale': strength,
               'region_motion_scales': scales, 'solver_version': 2,
               'fit_attempts': attempts,
               'requested_parameters': {name: p.to_dict() for name, p in parameters.items()},
               'effective_geometry': effective, 'iris_core': core_stats,
               'min_inverse_jacobian_determinant': determinant, 'min_inverse_stretch': low,
               'max_inverse_stretch': high,
               'outside_edit_mask_identical': bool(np.array_equal(result[mask==0], pixels[mask==0])),
               'changed_pixels': int(np.any(result != pixels, axis=2).sum()),
               'note': 'Joint map; one resampling from original. Iris protection excludes eyelid occlusion transitions.'}
    return Image.fromarray(result), Image.fromarray(mask), metrics
