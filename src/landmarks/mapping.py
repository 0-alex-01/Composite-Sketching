"""Versioned MediaPipe-478 -> existing editor landmarks, in image coordinates.

These are geometric estimates, not a claim of visible anatomical boundaries.
Source topology: MediaPipe Tasks FaceLandmarksConnections (Apache-2.0).
"""
import importlib
import numpy as np

FEATURES = ('eyes', 'eyebrows', 'nose', 'lips', 'upper_lip', 'lower_lip', 'mouth')
MAPPING_VERSION = 1
UNSUPPORTED = {
    'neck': 'Hals vorerst ausgenommen.',
    'ears': 'Kein passendes Ohrkonturmodell; manuelle Markierung verwenden.',
    'hair': 'Gesichtsmesh liefert keine Haaraußenkontur.',
    'face': 'Unser Kontureditor benötigt den tatsächlichen Haaransatz, nicht nur eine Stirn-Meshkontur.',
    'cloth': 'Kragen liegt außerhalb des Gesichtsmeshs.',
}

# Chains are anatomical groups; names are assigned later from actual image X.
EYES = (
    ([133,173,157,158,159,160,161,246,33], [133,155,154,153,145,144,163,7,33], 468, [469,470,471,472]),
    ([362,398,384,385,386,387,388,466,263], [362,382,381,380,374,373,390,249,263], 473, [474,475,476,477]),
)
BROWS = (
    ([107,66,105,63,70], [55,65,52,53,46]),
    ([336,296,334,293,300], [285,295,282,283,276]),
)
LIP_INDICES = [61,40,37,0,267,270,291,321,17,91,13,14]
NOSE_INDICES = [168,196,419,45,4,275,48,278,97,326,2]


def _points(pixel_xy):
    points = np.asarray(pixel_xy, dtype=float)
    if points.shape != (478,2) or not np.isfinite(points).all():
        raise ValueError('Für den Adapter sind genau 478 endliche [x,y]-Punkte erforderlich.')
    return points


def sample_chain(chain, start, end, fractions):
    """Sample along the corner axis, matching the eye editor's 25/50/75% points."""
    axis = end-start
    length2 = float(axis@axis)
    if length2 < 1:
        raise ValueError('Konturenden liegen zu nah beieinander.')
    t = (chain-start)@axis/length2
    if (np.diff(t) < -1e-3).any():
        raise ValueError('Kontur läuft nicht geordnet zwischen den Endpunkten; Pose oder Verdeckung prüfen.')
    if t[0] > min(fractions)+1e-3 or t[-1] < max(fractions)-1e-3:
        raise ValueError('Kontur deckt die benötigten Zwischenpunkte nicht ab.')
    return np.column_stack([np.interp(fractions,t,chain[:,i]) for i in range(2)])


def _region(points):
    return {'points': np.asarray(points).tolist(), 'support_scale': 1.,
            'annotation_source': 'mediapipe_mesh_estimate', 'mapping_version': MAPPING_VERSION}


def _image_sides(groups):
    groups = sorted(groups, key=lambda group: group[0])
    return dict(zip(('image-left','image-right'), (group[1] for group in groups)))


def eye_regions(points):
    groups = []
    for upper_ids,lower_ids,iris_id,rim_ids in EYES:
        upper,lower = points[upper_ids],points[lower_ids]
        # Resolve the nose-side corner spatially instead of assuming image mirroring.
        if np.linalg.norm(upper[0]-points[1]) > np.linalg.norm(upper[-1]-points[1]):
            upper,lower = upper[::-1],lower[::-1]
        inner,outer = upper[0],upper[-1]
        top = sample_chain(upper,inner,outer,[.25,.5,.75])
        bottom = sample_chain(lower,inner,outer,[.25,.5,.75])
        iris = points[iris_id]
        radius = float(np.median(np.linalg.norm(points[rim_ids]-iris,axis=1)))
        eye = {'contour': np.vstack([inner,top,outer,bottom[::-1]]).tolist(),
               'iris_center': iris.tolist(), 'iris_radius': radius, 'support_scale': 1.,
               'annotation_source': 'mediapipe_mesh_estimate', 'mapping_version': MAPPING_VERSION}
        groups.append((float((inner[0]+outer[0])/2),eye))
    return _image_sides(groups)


def brow_regions(points):
    groups = []
    for upper_ids,lower_ids in BROWS:
        upper,lower = points[upper_ids],points[lower_ids]
        inner,outer = (upper[0]+lower[0])/2,(upper[-1]+lower[-1])/2
        if np.linalg.norm(inner-points[1]) > np.linalg.norm(outer-points[1]):
            upper,lower = upper[::-1],lower[::-1]
            inner,outer = outer,inner
        # The two edges may end at slightly different longitudinal coordinates.
        top = sample_chain(upper,upper[0],upper[-1],[1/3,2/3])
        bottom = sample_chain(lower,lower[0],lower[-1],[1/3,2/3])
        region = _region(np.vstack([upper[0],top,upper[-1],lower[-1],bottom[::-1],lower[0]]))
        groups.append((float((inner[0]+outer[0])/2),region))
    return _image_sides(groups)


def lip_region(points):
    lips = points[LIP_INDICES].copy()
    if lips[0,0] > lips[6,0]:
        lips = lips[[6,5,4,3,2,1,0,9,8,7,10,11]]
    region=_region(lips)
    nose_ids=[168,196,45,48,2,278,275,419]
    region['protected_polygons']=[points[nose_ids].tolist()]
    gap=float(lips[:10,1].min()-points[2,1])
    region['protection_fade_px']=max(4.,min(24.,gap*.8))
    return region


def nose_region(points):
    nose = points[NOSE_INDICES].copy()
    # No explicit nostril-center landmark is available in this mesh. Use a
    # documented midpoint estimate, never describe it as a detected hole center.
    nose[8] = (points[97]+points[98])/2
    nose[9] = (points[326]+points[327])/2
    for a,b in ((1,2),(3,5),(6,7),(8,9)):
        if nose[a,0] > nose[b,0]:
            nose[[a,b]] = nose[[b,a]]
    region = _region(nose)
    # Ordered outer lip contour: the shared deformation envelope keeps it fixed.
    lip_ids = [61,185,40,39,37,0,267,269,270,409,291,375,321,405,314,17,84,181,91,146]
    region["protected_polygons"] = [points[lip_ids].tolist()]
    # A four-pixel cutoff creates a near-discontinuous inverse map on FFHQ.
    # Keep the lip itself fixed and use the measured philtrum as elastic tissue.
    gap = float(points[lip_ids, 1].min()-nose[10, 1])
    height = float(nose[10, 1]-nose[0, 1])
    region['protection_fade_px'] = max(4., min(max(8., gap), max(8., height*.4)))
    region['protection_transition'] = 'nose_to_lip_bridge_v1'
    region['approximation_notes'] = ['Nasenlochpunkte sind Mittelpunktschätzungen aus Meshpunkten.',
                                     'Spitzen-, Rücken- und Flügelpunkte benötigen Sichtprüfung.']
    return region


def build_annotations(pixel_xy, size, features=FEATURES):
    """Validate every adapter result; return valid regions plus explicit failures."""
    points = _points(pixel_xy)
    from src.warping.common.model import validate_region
    from src.warping.eyes.landmarks import validate_eye
    annotations, failures = {}, {}
    for feature in features:
        if feature not in FEATURES:
            raise ValueError(f'Nicht unterstützter Landmarkenadapter: {feature}')
        try:
            if feature == 'eyes':
                candidates = eye_regions(points)
            elif feature == 'eyebrows':
                candidates = brow_regions(points)
            elif feature == 'nose':
                candidates = {'nose': nose_region(points)}
            else:
                candidates = {feature: lip_region(points)}
        except ValueError as error:
            failures[feature] = {'all': str(error)}
            continue
        valid = {}
        for name,region in candidates.items():
            try:
                if feature == 'eyes':
                    validate_eye(region,size)
                else:
                    spec = importlib.import_module(f'src.warping.{feature}.model').SPEC
                    validate_region(region,spec,size)
                valid[name] = region
            except ValueError as error:
                failures.setdefault(feature,{})[name] = str(error)
        if valid:
            annotations[feature] = valid
    return annotations,failures
