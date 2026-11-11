"""Resize or move one eye class, preserving all other semantic features."""
import numpy as np
from PIL import Image

from .labels import validate_labels

EYE_CLASSES = {'left-eye': 4, 'right-eye': 5}


def edit_eye(labels, eye, *, width=1.0, height=1.0, shift_y=0):
    labels = validate_labels(labels)
    if eye not in EYE_CLASSES:
        raise ValueError('Auge muss left-eye oder right-eye sein.')
    if not 0.5 <= width <= 1.5 or not 0.5 <= height <= 1.5:
        raise ValueError('Augenbreite und -höhe müssen zwischen 0.5 und 1.5 liegen.')
    if not isinstance(shift_y, int) or not -32 <= shift_y <= 32:
        raise ValueError('Vertikale Augenverschiebung muss eine ganze Pixelzahl in -32..32 sein.')
    class_id = EYE_CLASSES[eye]
    selected = labels == class_id
    ys, xs = np.where(selected)
    if not len(xs):
        raise ValueError(f'Kein {eye} (Klasse {class_id}) in der Maske gefunden.')
    if width == height == 1 and shift_y == 0:
        return labels.copy()
    left, right, top, bottom = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    new_width = max(1, round((right - left) * width))
    new_height = max(1, round((bottom - top) * height))
    new_left = round((left + right - new_width) / 2)
    new_top = round((top + bottom - new_height) / 2) + shift_y
    if new_left < 0 or new_top < 0 or new_left + new_width > labels.shape[1] or new_top + new_height > labels.shape[0]:
        raise ValueError('Das neue Auge würde den Bildrand überschreiten.')
    resized = np.array(Image.fromarray(selected[top:bottom, left:right]).resize(
        (new_width, new_height), Image.Resampling.NEAREST))
    proposed = np.zeros_like(selected)
    proposed[new_top:new_top + new_height, new_left:new_left + new_width] = resized
    if width <= 1 and height <= 1 and shift_y == 0:
        # Pure reduction never occupies new classes, even with noisy eye borders.
        proposed &= selected
    if not proposed.any():
        raise ValueError('Die Augenklasse verschwindet bei dieser Verkleinerung. Faktoren erhöhen.')
    collisions = proposed & ~np.isin(labels, [1, class_id])
    if collisions.any():
        ids, counts = np.unique(labels[collisions], return_counts=True)
        details = ', '.join(f'Klasse {int(i)}: {int(n)} Pixel' for i, n in zip(ids, counts))
        raise ValueError(f'Das neue Auge würde andere Bereiche überschreiben ({details}). '
                         'Verschiebung/Größe reduzieren oder Segmentierung prüfen.')
    result = labels.copy()
    result[selected] = 1
    result[proposed] = class_id
    return result
