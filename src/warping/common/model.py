"""Feature-independent parameter and landmark contracts."""
from dataclasses import asdict, dataclass, fields
from typing import ClassVar
import math
import numpy as np


@dataclass(frozen=True)
class Control:
    name: str
    label: str
    low: float
    high: float
    unit: str = 'value'


class NumericParameters:
    def __post_init__(self):
        controls = {c.name: c for c in self.CONTROLS}
        for item in fields(self):
            value = getattr(self, item.name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f'{item.name}: endliche Zahl erforderlich.')
            control = controls[item.name]
            low, high = (-4096, 4096) if control.unit == 'px' else (control.low, control.high)
            if not low <= value <= high:
                raise ValueError(f'{item.name}: erlaubter Bereich {low} bis {high}.')

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class SpatialParameters(NumericParameters):
    """Conservative common controls; translations are image pixels."""
    size: float = 1.
    width: float = 1.
    height: float = 1.
    tilt_deg: float = 0.
    shift_x: float = 0.
    shift_y: float = 0.
    CONTROLS: ClassVar = (
        Control('size', 'Gesamtgröße', .8, 1.2),
        Control('width', 'Breite', .75, 1.25),
        Control('height', 'Höhe', .75, 1.25),
        Control('tilt_deg', 'Drehung (Grad)', -12, 12),
        Control('shift_x', 'X (px)', -.15, .15, 'px'),
        Control('shift_y', 'Y (px)', -.15, .15, 'px'))


def scale_shape(source, p):
    center = (source.min(axis=0)+source.max(axis=0))/2
    return center+(source-center)*[p.size*p.width, p.size*p.height]


@dataclass(frozen=True)
class FeatureSpec:
    key: str
    title: str
    parameter_type: type
    labels: tuple
    outline: tuple
    presets: dict
    transform: object
    paired: bool = False

    def names(self, selection):
        if not self.paired:
            if selection not in (None, 'all', self.key):
                raise ValueError(f'Für {self.title}: --select ohne Wert verwenden.')
            return [self.key]
        if selection in ('all', 'both', None):
            return ['image-left', 'image-right']
        if selection not in ('image-left', 'image-right'):
            raise ValueError('image-left, image-right oder both wählen.')
        return [selection]


def validate_region(region, spec, size):
    points = np.asarray(region['points'], dtype=float)
    if points.shape != (len(spec.labels), 2) or not np.isfinite(points).all():
        raise ValueError(f'{spec.title}: {len(spec.labels)} endliche [x,y]-Punkte erforderlich.')
    if (points < 0).any() or (points >= np.asarray(size)).any():
        raise ValueError('Markierungen liegen außerhalb des Bildes.')
    span = np.ptp(points, axis=0)
    if span.min() < 4 or span.max() < 12:
        raise ValueError('Markierte Region ist zu klein oder flach.')
    outline = points[list(spec.outline)]
    if (abs(polygon_area(outline)) < 8 or self_intersects(outline)
            or (np.linalg.norm(outline-np.roll(outline, 1, axis=0), axis=1) < 1e-4).any()):
        raise ValueError('Kontur kreuzt sich oder hat falsche Punktreihenfolge.')
    if spec.key == 'nose':
        if not (points[6, 0] < points[7, 0] and points[0, 1] < points[4, 1] < points[10, 1]):
            raise ValueError('Nasenwurzel, Spitze, Unterkante oder Bildseiten vertauscht.')
    elif spec.key in ('lips', 'upper_lip', 'lower_lip', 'mouth'):
        if points[0, 0] >= points[6, 0] or points[10, 1] > points[11, 1]+1:
            raise ValueError('Lippenwinkel oder innere Ober-/Unterlippe vertauscht.')
    elif spec.key == 'neck':
        if not (points[0, 0] < points[6, 0] and points[2, 0] < points[4, 0]
                and points[7, 1] < points[3, 1]):
            raise ValueError('Hals: obere/untere Grenze oder Bildseiten vertauscht.')
    elif spec.key == 'face':
        if not (points[0, 1] < points[6, 1]
                and all(points[a, 0] < points[b, 0] for a, b in [(1, 11), (2, 10), (3, 9), (4, 8), (5, 7)])):
            raise ValueError('Gesicht: Kontur von Haaransatz über bildlinke Seite zum Kinn und rechts zurück markieren.')
    elif spec.key == 'hair':
        if not (points[0, 0] < points[6, 0] and points[11, 0] < points[7, 0]
                and points[3, 1] < points[9, 1]):
            raise ValueError('Haare: Außenkontur und Haaransatz oder Bildseiten vertauscht.')
    elif spec.key == 'cloth':
        if not (points[0, 0] < points[4, 0] and points[7, 0] < points[5, 0]
                and points[6, 1] < points[2, 1]):
            raise ValueError('Kragen: äußere/innere Kontur oder Bildseiten vertauscht.')
    elif spec.key == 'eyebrows':
        inner, outer = (points[0]+points[7])/2, (points[3]+points[4])/2
        axis = outer-inner
        if np.linalg.norm(axis) < 12:
            raise ValueError('Braue: inneren und äußeren Ansatz getrennt markieren.')
        up = np.array([axis[1], -axis[0]])
        if up[1] > 0:
            up = -up
        if any((points[a]-points[b])@up <= 0 for a, b in [(0, 7), (1, 6), (2, 5), (3, 4)]):
            raise ValueError('Braue: obere und untere Konturpunkte vertauscht.')
    scale = float(region.get('support_scale', 1.))
    if not np.isfinite(scale) or not .75 <= scale <= 1.8:
        raise ValueError('support_scale muss zwischen 0.75 und 1.8 liegen.')
    fixed = np.asarray(region.get('fixed_points', []), dtype=float)
    if fixed.size and (fixed.ndim != 2 or fixed.shape[1] != 2 or not np.isfinite(fixed).all()
                       or (fixed < 0).any() or (fixed >= np.asarray(size)).any()):
        raise ValueError('Ungültige Fixpunkte.')
    if region.get('protected_polygons'):
        from ..background.protection import validate_polygons
        validate_polygons(region['protected_polygons'], size)
    return points


def polygon_area(points):
    return float(np.sum(points[:, 0]*np.roll(points[:, 1], -1)-points[:, 1]*np.roll(points[:, 0], -1))/2)


def self_intersects(points):
    def cross(a, b, c):
        v, w = b-a, c-a
        return v[0]*w[1]-v[1]*w[0]
    for i in range(len(points)):
        a, b = points[i], points[(i+1) % len(points)]
        if np.linalg.norm(a-b) < .1:
            return True
        for j in range(i+2, len(points)):
            if (j+1) % len(points) == i:
                continue
            c, d = points[j], points[(j+1) % len(points)]
            if cross(a, b, c)*cross(a, b, d) < -1e-8 and cross(c, d, a)*cross(c, d, b) < -1e-8:
                return True
    return False


def finish_transform(source, target, p):
    center = (source.min(axis=0)+source.max(axis=0))/2
    angle = np.deg2rad(p.tilt_deg)
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    span = np.ptp(source, axis=0)
    if max(abs(p.shift_x), abs(p.shift_y)) > max(span)*.4:
        raise ValueError('Verschiebung auf 40% der Merkmalsgröße begrenzt.')
    return (target-center)@rotation.T+center+[p.shift_x, p.shift_y]
