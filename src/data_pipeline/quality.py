"""Measured quality signals; unknown occlusions are explicitly unmeasured."""
import numpy as np
from scipy.ndimage import laplace

DEFAULTS = dict(version=1, max_yaw=15., max_pitch=15., max_roll=10.,
                min_side=256, min_sharpness=35., max_mouth_open=.10, min_eye_open=.12,
                max_dark_fraction=.35, max_bright_fraction=.35,
                require_occlusion_check=False, hand_model=None, segment_occlusions=False,
                max_hand_overlap=.02, min_semantic_visibility=.25, max_hair_overlap=.12,
                review_glasses=False, max_expression=.65)


def assess(image, detection, config):
    gray = np.asarray(image.resize((256,256)).convert('L'), dtype=float)
    quality = dict(sharpness=float(laplace(gray).var()),
                   dark_fraction=float((gray < 12).mean()), bright_fraction=float((gray > 245).mean()))
    hard, review = [], []
    if min(image.size) < config['min_side']: hard.append('resolution_too_small')
    if quality['sharpness'] < config['min_sharpness']: review.append('low_sharpness')
    for name in ('dark','bright'):
        if quality[name+'_fraction'] > config['max_'+name+'_fraction']: review.append(name+'_exposure')
    if detection.get('error'):
        hard.append('multiple_faces' if 'Gesichter' in detection['error'] else 'landmarks_failed')
        return dict(status='rejected', reasons=hard, preferences=review, quality=quality,
                    error=detection['error'], yaw=None,pitch=None,roll=None,confidence=None,
                    occlusions={'status':'not_measured'})
    p = np.asarray(detection['pixel_xy'])
    distance = lambda a,b: float(np.linalg.norm(p[a]-p[b]))
    face_width = distance(234,454)
    if face_width < 1: raise ValueError('Degenerierte Gesichtsgeometrie.')
    quality.update(nose_width=distance(98,327)/face_width,
                   mouth_width=distance(61,291)/face_width,
                   face_aspect=distance(10,152)/face_width,
                   eye_spacing=distance(133,362)/face_width,
                   lip_height=distance(0,17)/max(distance(61,291),1),
                   mouth_open=distance(13,14)/max(distance(61,291),1),
                   eye_open=min(distance(159,145)/max(distance(33,133),1),
                                distance(386,374)/max(distance(263,362),1)))
    pose = dict(yaw=None,pitch=None,roll=None)
    matrix = detection.get('facial_transformation_matrix')
    if matrix is not None:
        r = np.asarray(matrix)[:3,:3]
        r = r/np.linalg.norm(r,axis=0)
        pose = dict(yaw=float(np.degrees(np.arctan2(r[0,2],r[2,2]))),
                    pitch=float(np.degrees(np.arctan2(-r[1,2],np.hypot(r[1,0],r[1,1])))),
                    roll=float(np.degrees(np.arctan2(r[1,0],r[0,0]))))
        for name, value in pose.items():
            if abs(value) > config['max_'+name]: review.append('pose_'+name)
    else: review.append('pose_unavailable')
    if quality['mouth_open'] > config['max_mouth_open']: review.append('mouth_open')
    if quality['eye_open'] < config['min_eye_open']: review.append('eyes_closed_or_occluded')
    blend=detection.get('blendshapes') or {}
    if blend:
        quality['expression_strength']=max(blend.get(name,0.) for name in (
            'mouthSmileLeft','mouthSmileRight','mouthFrownLeft','mouthFrownRight',
            'browInnerUp','jawOpen','mouthPucker'))
        if quality['expression_strength']>config['max_expression']:review.append('strong_expression')
    else:quality['expression_strength']=None
    if (p.min(axis=0)<2).any() or (p.max(axis=0)>np.asarray(image.size)-3).any(): review.append('face_cropped')
    from .occlusion import review_reasons
    occlusions=dict(detection.get('occlusions') or {})
    review.extend(review_reasons(occlusions,config))
    # Even successful parsing/hand detection cannot establish absence of
    # sunglasses, generic objects or medical masks. Do not silently accept it.
    occlusions.update(status='partially_measured' if occlusions else 'not_measured',
                      unavailable=['objects','sunglasses','face_mask'])
    if 'hands' not in occlusions:occlusions['unavailable'].append('hands')
    if 'semantic' not in occlusions:occlusions['unavailable'].append('hair_occlusion')
    if config['require_occlusion_check']: review.append('occlusion_unverified')
    return dict(status='rejected' if hard else 'review' if review else 'accepted',
                reasons=hard, preferences=review, quality=quality, **pose, confidence=None,
                quality_score=max(0.,1.-.12*len(review)),
                occlusions=occlusions,
                landmarks=detection['pixel_xy'], landmark_model=detection.get('model'),
                mediapipe_version=detection.get('mediapipe_version'))
