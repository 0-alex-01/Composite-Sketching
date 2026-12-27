"""One source of truth for permitted controls and three bounded intensities."""
from dataclasses import dataclass, fields
from importlib import import_module

import numpy as np

from src.warping.common.model import Control
from src.warping.eyes.parameters import EyeParameters


FEATURES = ('nose', 'eyes', 'lips', 'ears', 'face', 'neck', 'eyebrows',
            'hair', 'cloth', 'mouth', 'upper_lip', 'lower_lip')
TITLES = dict(zip(FEATURES, ('Nase', 'Augen', 'Lippen', 'Ohren', 'Gesicht', 'Hals',
                           'Augenbrauen', 'Haare', 'Kleidung/Kragen', 'Mund', 'Oberlippe', 'Unterlippe')))
LEVELS = {'small': 0, 'medium': 1, 'strong': 2}

# EyeParameters predates the shared Control contract. Keep explicit semantic limits
# here; positions are fractions of eye width, gaze fractions of iris radius.
EYE_CONTROLS = (
    Control('size', 'Gesamtgröße', .8, 1.25),
    Control('width', 'Breite', .6, 1.5), Control('opening', 'Lidöffnung', .4, 1.7),
    Control('upper_lid', 'Oberlidöffnung', .4, 1.7),
    Control('lower_lid', 'Unterlidöffnung', .4, 1.7),
    Control('tilt_deg', 'Außenwinkel anheben (positiv)', -25, 25),
    *(Control(n, label, -.12, .12) for n, label in (
        ('upper_curve', 'Oberlid nach oben wölben'), ('lower_curve', 'Unterlid anheben'))),
    *(Control(n, label, -.2, .2) for n, label in (
        ('inner_lift', 'Inneren Augenwinkel anheben'), ('outer_lift', 'Äußeren Augenwinkel anheben'))),
    Control('shift_x', 'Im Bild nach rechts verschieben', -.15, .15, 'px'),
    Control('shift_y', 'Im Bild nach unten verschieben', -.15, .15, 'px'),
    Control('spacing', 'Abstand vergrößern', -.15, .15, 'px'),
    Control('iris_scale', 'Irisgröße', .75, 1.25),
    Control('gaze_x', 'Blick im Bild nach rechts', -.5, .5, 'iris'),
    Control('gaze_y', 'Blick im Bild nach unten', -.5, .5, 'iris'),
)


def spec_for(feature):
    if feature not in FEATURES or feature == 'eyes':
        raise ValueError('Unbekanntes gemeinsames Warping-Merkmal.')
    return import_module(f'src.warping.{feature}.model').SPEC


@dataclass(frozen=True)
class Operation:
    region: str
    name: str
    label: str
    neutral: float
    low: float
    high: float
    unit: str

    def value(self, direction, intensity):
        sign = 1 if direction == 'increase' else -1
        # Shared strengths: factors ±8/16/24%, rotations ±2/4/6°,
        # offsets ±1/2/3% of feature extent, gaze ±5/10/15% iris radius.
        amounts = ((.08, .16, .24) if self.neutral == 1 else
                   (2., 4., 6.) if self.name == 'tilt_deg' else
                   (.05, .10, .15) if self.unit == 'iris' else (.01, .02, .03))
        if self.region == 'nose' and self.name == 'height' and sign < 0:
            amounts = spec_for('nose').parameter_type.SHORTENING_LEVELS
        limit = self.high-self.neutral if sign > 0 else self.neutral-self.low
        # Narrow controls still have three distinct levels, never silently clip two
        # strengths to the same value.
        magnitude = amounts[LEVELS[intensity]] * min(1., limit/amounts[-1])
        # Floating-point roundoff at the endpoint must not cross a strict engine limit.
        return min(self.high, max(self.low, self.neutral + sign*magnitude))


def catalog():
    result = {}
    for feature in FEATURES:
        parameter_type = EyeParameters if feature == 'eyes' else spec_for(feature).parameter_type
        controls = EYE_CONTROLS if feature == 'eyes' else parameter_type.CONTROLS
        defaults = {f.name: f.default for f in fields(parameter_type)}
        for c in controls:
            result[(feature, c.name)] = Operation(feature, c.name, c.label,
                                                 defaults[c.name], c.low, c.high, c.unit)
    return result


CATALOG = catalog()


def parameters(instruction, annotation):
    """Resolve a validated symbolic operation into absolute, neutral-based controls."""
    op = CATALOG[(instruction['region'], instruction['operation'])]
    value = op.value(instruction['direction'], instruction['intensity'])
    if op.unit in ('px', 'iris'):
        points = np.asarray(annotation['contour' if op.region == 'eyes' else 'points'], dtype=float)
        extent = (np.linalg.norm(points[4]-points[0]) if op.region == 'eyes'
                  else np.ptp(points, axis=0).max())
        value *= annotation['iris_radius'] if op.unit == 'iris' else extent
    cls = EyeParameters if op.region == 'eyes' else spec_for(op.region).parameter_type
    return cls(**{op.name: value})


def describe_catalog():
    return [{'region': f, 'title': TITLES[f], 'operation': n, 'meaning': op.label}
            for (f, n), op in CATALOG.items()]
