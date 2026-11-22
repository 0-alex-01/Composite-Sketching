"""Serializable controls in an eye-local frame, suitable for a future prompt layer."""
from dataclasses import asdict, dataclass, fields
import math


@dataclass(frozen=True)
class EyeParameters:
    # Positive tilt lifts the temporal (outer) corner on either image side.
    tilt_deg: float = 0.
    width: float = 1.
    opening: float = 1.
    upper_lid: float = 1.
    lower_lid: float = 1.
    # Curve and corner lifts are fractions of the original corner distance.
    upper_curve: float = 0.
    lower_curve: float = 0.
    inner_lift: float = 0.
    outer_lift: float = 0.
    shift_x: float = 0.
    shift_y: float = 0.
    spacing: float = 0.
    iris_scale: float = 1.
    gaze_x: float = 0.
    gaze_y: float = 0.
    iris_mode: str = 'follow'
    size: float = 1.

    def __post_init__(self):
        limits = {'tilt_deg': (-25, 25), 'size': (.8, 1.25), 'width': (.6, 1.5), 'opening': (.4, 1.7),
                  'upper_lid': (.4, 1.7), 'lower_lid': (.4, 1.7),
                  'upper_curve': (-.12, .12), 'lower_curve': (-.12, .12),
                  'inner_lift': (-.2, .2), 'outer_lift': (-.2, .2),
                  'iris_scale': (.75, 1.25)}
        for item in fields(self):
            value = getattr(self, item.name)
            if item.name == 'iris_mode':
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f'{item.name}: endliche Zahl erforderlich.')
            if item.name in limits:
                low, high = limits[item.name]
                if not low <= value <= high:
                    raise ValueError(f'{item.name}: erlaubter Bereich {low} bis {high}.')
        if self.iris_mode not in ('fixed', 'follow', 'free'):
            raise ValueError('iris_mode: fixed, follow oder free wählen.')
        if self.iris_mode == 'fixed' and (self.gaze_x or self.gaze_y or self.iris_scale != 1):
            raise ValueError('Eine fixierte Iris erlaubt keine Blick- oder Größenänderung.')
        if self.iris_mode == 'free' and (self.gaze_x or self.gaze_y or self.iris_scale != 1):
            raise ValueError('Für explizite Irisgröße/Blickrichtung iris_mode=follow verwenden.')

    def to_dict(self):
        return asdict(self)


PRESETS = {
    'neutral': {}, 'upturned': {'tilt_deg': 8}, 'downturned': {'tilt_deg': -8},
    'wider': {'width': 1.15}, 'narrower': {'width': .85},
    'more-open': {'opening': 1.2}, 'squint': {'opening': .75},
    'upper-lid-lift': {'upper_lid': 1.25}, 'lower-lid-lift': {'lower_lid': .75},
    'rounder': {'width': .95, 'opening': 1.2},
    'larger': {'size': 1.1}, 'smaller': {'size': .9},
}
