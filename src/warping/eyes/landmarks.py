"""Eye contours, manual annotation and migration from existing MaskGAN masks."""
import numpy as np


def validate_eye(eye, size):
    contour = np.asarray(eye['contour'], dtype=float)
    iris = np.asarray(eye['iris_center'], dtype=float)
    # inner, 3 upper points inner->outer, outer, 3 lower points outer->inner
    if contour.shape != (8, 2) or iris.shape != (2,):
        raise ValueError('Pro Auge: acht Konturpunkte und ein Iriszentrum erforderlich.')
    if not np.isfinite(contour).all() or not np.isfinite(iris).all():
        raise ValueError('Nichtendliche Landmarken.')
    all_points = np.vstack([contour, iris])
    if (all_points < 0).any() or (all_points >= np.asarray(size)).any():
        raise ValueError('Landmarken außerhalb des Bildes.')
    if np.linalg.norm(contour[4]-contour[0]) < 12:
        raise ValueError('Augenbreite unter 12 Pixeln oder falsche Augenwinkel.')
    if not np.isfinite(eye['iris_radius']) or not 1 <= eye['iris_radius'] < np.linalg.norm(contour[4]-contour[0])*.45:
        raise ValueError('Unplausibler Irisradius.')
    if len(np.unique(contour, axis=0)) != 8:
        raise ValueError('Konturpunkte müssen verschieden sein.')
    support = float(eye.get('support_scale', 1.))
    if not np.isfinite(support) or not .75 <= support <= 1.8:
        raise ValueError('support_scale muss zwischen 0.75 und 1.8 liegen.')
    fixed = np.asarray(eye.get('fixed_points', []), dtype=float)
    if fixed.size and (fixed.ndim != 2 or fixed.shape[1] != 2 or not np.isfinite(fixed).all()
                       or (fixed < 0).any() or (fixed >= np.asarray(size)).any()):
        raise ValueError('fixed_points müssen gültige Bildkoordinaten sein.')
    # Upper and lower points must lie on their named sides of the corner axis.
    axis = contour[4]-contour[0]; axis /= np.linalg.norm(axis)
    up = np.array([axis[1], -axis[0]])
    if up[1] > 0:
        up = -up
    upper = (contour[1:4]-contour[0])@up
    lower = (contour[5:8]-contour[0])@up
    if (upper <= .1).any() or (lower >= -.1).any():
        raise ValueError('Ober-/Unterlid oder Reihenfolge falsch. Kontur wie in der Anleitung markieren.')
    length = np.linalg.norm(contour[4]-contour[0])
    for points in (contour[1:4], contour[5:8][::-1]):
        t = (points-contour[0])@axis/length
        if not (0 < t[0] < t[1] < t[2] < 1):
            raise ValueError('Lidpunkte müssen geordnet zwischen innerem und äußerem Winkel liegen.')
    return contour, iris


def select_eyes(image, names):
    import matplotlib.pyplot as plt
    result = {}
    for name in names:
        fig, ax = plt.subplots(figsize=(12, 9))
        ax.imshow(image)
        labels = ['Innerer Winkel (Nase)', 'Äußerer Winkel (Schläfe)',
                  'Oberlid bei 25% von innen nach außen', 'Oberlid bei 50%', 'Oberlid bei 75%',
                  'Unterlid bei 25% von innen nach außen', 'Unterlid bei 50%', 'Unterlid bei 75%',
                  'Iriszentrum', 'Rand der Iris (Schutzradius)']
        clicks = []
        for i, label in enumerate(labels):
            ax.set_title(f'{name}: {i+1}/10 – {label}\nFenster schließen = Abbrechen')
            fig.canvas.draw_idle()
            click = plt.ginput(1, timeout=0)
            if not click:
                plt.close(fig)
                raise ValueError('Markierung abgebrochen.')
            clicks.append(np.array(click[0]))
            ax.plot(*click[0], 'r+')
        plt.close(fig)
        order = [0, 2, 3, 4, 1, 7, 6, 5]
        eye = {'contour': [clicks[i].tolist() for i in order],
               'iris_center': clicks[8].tolist(),
               'iris_radius': float(np.linalg.norm(clicks[9]-clicks[8])),
               'support_scale': 1., 'annotation_source': 'manual'}
        validate_eye(eye, image.size)
        result[name] = eye
    return result


def from_mask(image, labels, legacy, class_id):
    """Use semantic contours and existing user iris marks; never guess iris color."""
    from PIL import Image
    labels = np.asarray(Image.fromarray(labels).resize(image.size, Image.Resampling.NEAREST))
    selected = labels == class_id
    ys, xs = np.where(selected)
    if len(xs) < 12:
        raise ValueError('Augenklasse fehlt oder zu klein.')
    inner = np.asarray(legacy['inner_corner']); outer = np.asarray(legacy['outer_corner'])
    direction = outer-inner; length = np.linalg.norm(direction); direction /= length
    up = np.array([direction[1], -direction[0]])
    if up[1] > 0:
        up = -up
    coordinates = np.stack([xs, ys], axis=1)
    t = (coordinates-inner)@direction/length
    z = (coordinates-inner)@up
    upper, lower = [], []
    for fraction in (.25, .5, .75):
        strip = np.abs(t-fraction) <= .055
        if not strip.any():
            raise ValueError('Segmentierung hat Lücken. Bitte manuell markieren.')
        upper.append((inner+fraction*length*direction+np.max(z[strip])*up).tolist())
        lower.append((inner+fraction*length*direction+np.min(z[strip])*up).tolist())
    # Extra fixed anchors on eyebrows present in the supplied semantic mask.
    brows = np.isin(labels, [6, 7])
    by, bx = np.where(brows)
    near = np.hypot(bx-(inner[0]+outer[0])/2, by-(inner[1]+outer[1])/2) < length
    brow_points = np.stack([bx[near], by[near]], axis=1)
    fixed = brow_points[::max(1, len(brow_points)//16)][:16].tolist()
    eye = {'contour': [inner.tolist(), *upper, outer.tolist(), *lower[::-1]],
           'iris_center': legacy['iris_center'], 'iris_radius': legacy['iris_radius'],
           'support_scale': 1., 'fixed_points': fixed,
           'annotation_source': 'semantic_mask_plus_manual_iris_and_corners'}
    validate_eye(eye, image.size)
    return eye
