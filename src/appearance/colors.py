"""CPU-only CIELAB recoloring with separate luminance and exact outside-mask preservation."""
import re
import numpy as np
from PIL import Image
from .masks import validate_mask

XYZ = np.array([[.4124564, .3575761, .1804375], [.2126729, .7151522, .0721750], [.0193339, .1191920, .9503041]])
WHITE = np.array([.95047, 1., 1.08883])


def to_lab(rgb):
    value = np.asarray(rgb, dtype=float) / 255
    linear = np.where(value <= .04045, value / 12.92, ((value + .055) / 1.055) ** 2.4)
    xyz = (linear @ XYZ.T) / WHITE
    delta = 6 / 29
    f = np.where(xyz > delta ** 3, np.cbrt(xyz), xyz / (3 * delta ** 2) + 4 / 29)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], axis=-1)


def from_lab(lab):
    fy = (lab[..., 0] + 16) / 116
    f = np.stack([fy + lab[..., 1] / 500, fy, fy - lab[..., 2] / 200], axis=-1)
    delta = 6 / 29
    xyz = np.where(f > delta, f ** 3, 3 * delta ** 2 * (f - 4 / 29)) * WHITE
    linear = xyz @ np.linalg.inv(XYZ).T
    rgb = np.where(linear <= .0031308, 12.92 * linear,
                   1.055 * np.maximum(linear, 0) ** (1 / 2.4) - .055)
    return np.clip(rgb * 255, 0, 255)


def number(value, low, high, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or not low <= value <= high:
        raise ValueError(f'{label} muss zwischen {low} und {high} liegen.')
    return float(value)


def recolor(image, mask, *, color='#7d5036', amount=.5, brightness=0., saturation=1., preserve_luminance=True):
    mask = validate_mask(mask, image.size)
    if not isinstance(color, str) or not re.fullmatch(r'#[0-9a-fA-F]{6}', color):
        raise ValueError('Zielfarbe als #RRGGBB angeben.')
    amount = number(amount, 0, 1, 'Farbanteil')
    brightness = number(brightness, -25, 25, 'Helligkeitsänderung')
    saturation = number(saturation, 0, 2, 'Sättigung')
    if type(preserve_luminance) is not bool:
        raise ValueError('Helligkeit erhalten muss ein Wahrheitswert sein.')
    original = np.asarray(image.convert('RGB'))
    if amount == 0 and brightness == 0 and saturation == 1:
        return image.convert('RGB').copy()
    lab = to_lab(original)
    target = to_lab(np.array([int(color[i:i + 2], 16) for i in (1, 3, 5)]))
    alpha = np.asarray(mask, dtype=float) / 255
    edited = lab.copy()
    edited[..., 1:] = ((1 - amount) * lab[..., 1:] + amount * target[1:]) * saturation
    lightness_shift = 0 if preserve_luminance else amount * (target[0] - np.average(lab[..., 0], weights=alpha))
    edited[..., 0] = np.clip(lab[..., 0] + brightness + lightness_shift, 0, 100)
    result = np.rint(original * (1 - alpha[..., None]) + from_lab(edited) * alpha[..., None]).astype('uint8')
    result[alpha == 0] = original[alpha == 0]
    return Image.fromarray(result)
