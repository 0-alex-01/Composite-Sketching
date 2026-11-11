"""Resize a single lip label while preserving the other lip and mouth interior."""
import numpy as np
from PIL import Image

from .labels import validate_labels

LIP_CLASSES = {'upper-lip': 11, 'lower-lip': 12}


def edit_lip(labels, lip, *, width=1.0, height=1.0):
    labels = validate_labels(labels)
    if lip not in LIP_CLASSES:
        raise ValueError('Lippe muss upper-lip oder lower-lip sein.')
    if not 0.5 <= width <= 1.5 or not 0.5 <= height <= 1.5:
        raise ValueError('Lippenbreite und -höhe müssen zwischen 0.5 und 1.5 liegen.')
    class_id = LIP_CLASSES[lip]
    selected = labels == class_id
    ys, xs = np.where(selected)
    if not len(xs):
        raise ValueError(f'Keine {lip} (Klasse {class_id}) in der Maske gefunden.')
    if width == height == 1:
        return labels.copy()
    left, right, top, bottom = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    new_width = max(1, round((right - left) * width))
    new_left = round((left + right - new_width) / 2)
    if new_left < 0 or new_left + new_width > labels.shape[1]:
        raise ValueError('Die neue Lippe würde den Bildrand überschreiten.')
    # Resize width first. Height must follow each column's curved mouth boundary,
    # rather than anchoring the entire lip to one horizontal bounding-box edge.
    resized = np.array(Image.fromarray(selected[top:bottom, left:right]).resize(
        (new_width, bottom - top), Image.Resampling.NEAREST))
    proposed = np.zeros_like(selected)
    for column in range(new_width):
        positions = np.flatnonzero(resized[:, column])
        if not len(positions):
            continue
        column_top, column_bottom = int(positions[0]), int(positions[-1]) + 1
        column_height = max(1, round((column_bottom - column_top) * height))
        new_top = top + column_bottom - column_height if lip == 'upper-lip' else top + column_top
        if new_top < 0 or new_top + column_height > labels.shape[0]:
            raise ValueError('Die neue Lippe würde den Bildrand überschreiten.')
        scaled_column = np.array(Image.fromarray(resized[column_top:column_bottom, column:column + 1]).resize(
            (1, column_height), Image.Resampling.NEAREST))[:, 0]
        proposed[new_top:new_top + column_height, new_left + column] = scaled_column
    if width == 1 and height <= 1:
        # Thinning cannot add new lip pixels, including across small holes in a
        # noisy segmentation. Keep these holes and the other classes untouched.
        proposed &= selected
    collisions = proposed & ~np.isin(labels, [1, class_id])
    if collisions.any():
        ids, counts = np.unique(labels[collisions], return_counts=True)
        details = ', '.join(f'Klasse {int(i)}: {int(n)} Pixel' for i, n in zip(ids, counts))
        raise ValueError(f'Die neue Lippe würde andere Bereiche überschreiben ({details}). '
                         'Breiten-/Höhenfaktor reduzieren oder Segmentierung prüfen.')
    result = labels.copy()
    result[selected] = 1
    result[proposed] = class_id
    return result
