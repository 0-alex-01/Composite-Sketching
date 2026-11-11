"""Bound the visible MaskGAN edit by compositing onto the prepared original."""
import numpy as np
from PIL import Image, ImageFilter

from .labels import validate_labels

FEATURE_CLASSES = {'nose': 2, 'upper-lip': 11, 'lower-lip': 12,
                   'left-eye': 4, 'right-eye': 5}


def local_nose_mask(original, target, *, margin=6, feather=3):
    """Backward-compatible nose-only compositing mask."""
    return local_feature_mask(original, target, feature='nose', margin=margin, feather=feather)


def local_feature_mask(original, target, *, feature='nose', margin=6, feather=3):
    """Union of old/new selected feature, with a finite soft boundary.

    Distances are pixels at the working resolution. Alpha is exactly zero beyond
    the dilated support, and on all other non-skin classes in either label map.
    """
    if feature not in FEATURE_CLASSES:
        raise ValueError(f'Unbekanntes Merkmal: {feature}')
    class_id = FEATURE_CLASSES[feature]
    original, target = validate_labels(original), validate_labels(target)
    if original.shape != target.shape:
        raise ValueError('Original- und Zielmaske müssen gleich groß sein.')
    if not isinstance(margin, int) or not isinstance(feather, int) or min(margin, feather) < 0:
        raise ValueError('Rand und Übergang müssen nichtnegative ganze Pixelwerte sein.')
    selected = (original == class_id) | (target == class_id)
    if not selected.any():
        raise ValueError(f'Kein {feature} (Klasse {class_id}) für die lokale Bearbeitung gefunden.')
    source = Image.fromarray(selected.astype(np.uint8) * 255)
    core = source.filter(ImageFilter.MaxFilter(2 * margin + 1)) if margin else source
    if feather:
        alpha = np.array(core.filter(ImageFilter.GaussianBlur(feather)))
        support = np.array(core.filter(ImageFilter.MaxFilter(6 * feather + 1))) > 0
        alpha[~support] = 0
        # Keep the actual old/new feature fully generated; blur the surrounding rim.
        alpha[selected] = 255
    else:
        alpha = np.array(core)
    # Protect eyes, mouth, hair, etc., even when dilation reaches those features.
    allowed = np.isin(original, [1, class_id]) & np.isin(target, [1, class_id])
    alpha[~allowed] = 0
    return Image.fromarray(alpha)


def composite_local(original, generated, alpha):
    if original.size != generated.size or original.size != alpha.size:
        raise ValueError('Original, Modell-Ausgabe und Bearbeitungsmaske müssen gleich groß sein.')
    return Image.composite(generated.convert('RGB'), original.convert('RGB'), alpha.convert('L'))
