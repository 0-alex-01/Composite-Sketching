"""Numeric controls for cloth; factors neutral at 1, offsets at 0."""
from dataclasses import dataclass
from typing import ClassVar
from ..common.model import SpatialParameters, Control

@dataclass(frozen=True)
class ClothParameters(SpatialParameters):
    collar_width: float = 1.
    collar_depth: float = 0.
    left_lift: float = 0.
    right_lift: float = 0.
    CONTROLS: ClassVar = SpatialParameters.CONTROLS + (
        Control('collar_width', 'Kragenöffnung Breite', 0.8, 1.2),
        Control('collar_depth', 'Kragenausschnitt Tiefe', -0.08, 0.08),
        Control('left_lift', 'Kragen links heben', -0.06, 0.06),
        Control('right_lift', 'Kragen rechts heben', -0.06, 0.06),
    )
