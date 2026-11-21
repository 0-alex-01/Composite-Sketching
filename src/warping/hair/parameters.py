"""Numeric controls for hair; factors neutral at 1, offsets at 0."""
from dataclasses import dataclass
from typing import ClassVar
from ..common.model import SpatialParameters, Control

@dataclass(frozen=True)
class HairParameters(SpatialParameters):
    left_volume: float = 1.
    right_volume: float = 1.
    top_height: float = 1.
    hairline_lift: float = 0.
    hairline_curve: float = 0.
    CONTROLS: ClassVar = SpatialParameters.CONTROLS + (
        Control('left_volume', 'Volumen links', 0.85, 1.15),
        Control('right_volume', 'Volumen rechts', 0.85, 1.15),
        Control('top_height', 'Oberes Volumen', 0.85, 1.15),
        Control('hairline_lift', 'Haaransatz heben', -0.08, 0.08),
        Control('hairline_curve', 'Haaransatz Wölbung', -0.06, 0.06),
    )
