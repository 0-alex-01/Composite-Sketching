"""Find a verified joint map without unnecessarily limiting other regions."""
import numpy as np


def support_radii(source, target, center, radii):
    """Leave a flat interior for moving handles, instead of pinching at the fade.

    Expansion is capped for extreme/custom targets. Every resulting map still
    undergoes the same full-resolution distortion and image-boundary checks.
    """
    offsets = np.vstack([source, target])-center
    needed = np.max(np.abs(offsets), axis=0)/.55
    expanded = np.maximum(radii, needed)
    radius = np.max(np.linalg.norm(offsets/expanded, axis=1))
    expanded *= max(1., radius/.55)
    return np.minimum(expanded, radii*2.5)


def stationary_ring(supports, size):
    """Pin the outer boundary of the UNION, never the other active region.

    A separate fixed ring per feature used to put zero-motion constraints into
    the neighboring feature's moving tissue when supports overlapped.
    User-supplied fixed points are handled separately and remain mandatory.
    """
    angles = np.linspace(0, 2*np.pi, 20, endpoint=False)
    circle = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    ring = np.concatenate([center+circle*radii*.95 for center, radii in supports])
    keep = ((ring >= 0)&(ring < np.asarray(size))).all(axis=1)
    for center, radii in supports:
        radius = np.linalg.norm((ring-center)/radii, axis=1)
        keep &= radius >= .9
    return ring[keep]


def fit_strengths(build, names, *, auto_limit, distortion_indices):
    """Coarse bracket, refinement, then restore each region in the joint map.

    build(scales) returns None for an invalid target/constraint system, or a
    tuple whose first item is the full raster safety verdict. No unsafe probe
    is returned. The minimum of the region scales remains the legacy summary.
    """
    names = sorted(names)
    attempts = 0

    def probe(scales):
        nonlocal attempts
        attempts += 1
        return build(scales)

    def safe(data):
        return data is not None and data[0]

    full = dict.fromkeys(names, 1.)
    data = probe(full)
    if safe(data):
        return data, full, attempts
    if not auto_limit:
        raise ValueError('Ziel nicht schonend erreichbar. Stärke, Landmarken oder Schutz prüfen.')
    upper = 1.
    strength = 1.
    for _ in range(20):
        reduction = .85
        if data is not None:
            det, _, high = (data[i] for i in distortion_indices)
            if det < .35:
                reduction = min(reduction, .9*.65/max(1-det, 1e-9))
            if high > 2:
                reduction = min(reduction, .9/max(high-1, 1e-9))
        upper = strength
        strength *= max(.2, reduction)
        data = probe(dict.fromkeys(names, strength))
        if safe(data):
            break
    else:
        raise ValueError('Verformung nicht schonend erreichbar. Markierungen oder Schutz prüfen.')

    # The old coarse step could jump straight from 100% to 20% and stop.
    # Keep that safe solution, but recover the skipped feasible interval.
    scales = dict.fromkeys(names, strength)
    best = data
    lower = strength
    for _ in range(5):
        middle = (lower+upper)/2
        candidate = dict.fromkeys(names, middle)
        trial = probe(candidate)
        if safe(trial):
            lower, scales, best = middle, candidate, trial
        else:
            upper = middle

    # A difficult right eye must not automatically reduce the left eye too.
    # Restore a region only if the COMPLETE combined map passes all checks.
    if len(names) > 1:
        for name in names:
            candidate = dict(scales, **{name: 1.})
            trial = probe(candidate)
            if safe(trial):
                scales, best = candidate, trial
                continue
            lower, upper = scales[name], 1.
            for _ in range(4):
                middle = (lower+upper)/2
                candidate = dict(scales, **{name: middle})
                trial = probe(candidate)
                if safe(trial):
                    lower, scales, best = middle, candidate, trial
                else:
                    upper = middle
    if min(scales.values()) < .1:
        raise ValueError('Weniger als 10% in mindestens einer Region erreichbar; Landmarken/Schutz prüfen.')
    return best, scales, attempts
