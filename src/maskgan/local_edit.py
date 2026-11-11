"""Bound the visible MaskGAN edit by compositing onto the prepared original."""
import numpy as np
from PIL import Image, ImageFilter

from .labels import validate_labels


def local_nose_mask(original, target, *, margin=6, feather=3):
    """Union of old/new nose, with a finite soft boundary and protected features.

    Distances are pixels at the working resolution. Alpha is exactly zero beyond
    the dilated support, and on non-skin/non-nose classes in either label map.
    """
    original, target = validate_labels(original), validate_labels(target)
    if original.shape != target.shape:
        raise ValueError('Original- und Zielmaske müssen gleich groß sein.')
    if not isinstance(margin, int) or not isinstance(feather, int) or min(margin, feather) < 0:
        raise ValueError('Rand und Übergang müssen nichtnegative ganze Pixelwerte sein.')
    nose = (original == 2) | (target == 2)
    if not nose.any():
        raise ValueError('Keine Nase (Klasse 2) für die lokale Bearbeitung gefunden.')
    source = Image.fromarray(nose.astype(np.uint8) * 255)
    core = source.filter(ImageFilter.MaxFilter(2 * margin + 1)) if margin else source
    if feather:
        alpha = np.array(core.filter(ImageFilter.GaussianBlur(feather)))
        support = np.array(core.filter(ImageFilter.MaxFilter(6 * feather + 1))) > 0
        alpha[~support] = 0
        # Keep the actual old/new nose fully generated; blur the surrounding rim.
        alpha[nose] = 255
    else:
        alpha = np.array(core)
    # Protect eyes, mouth, hair, etc., even when dilation reaches those features.
    allowed = np.isin(original, [1, 2]) & np.isin(target, [1, 2])
    alpha[~allowed] = 0
    return Image.fromarray(alpha)


def composite_local(original, generated, alpha):
    if original.size != generated.size or original.size != alpha.size:
        raise ValueError('Original, Modell-Ausgabe und Bearbeitungsmaske müssen gleich groß sein.')
    return Image.composite(generated.convert('RGB'), original.convert('RGB'), alpha.convert('L'))
