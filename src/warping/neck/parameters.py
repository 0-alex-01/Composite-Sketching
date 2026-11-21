"""Numeric controls for neck; factors neutral at 1, offsets at 0."""
from dataclasses import dataclass
from typing import ClassVar
from ..common.model import SpatialParameters, Control

@dataclass(frozen=True)
class NeckParameters(SpatialParameters):
    upper_width: float = 1.
    lower_width: float = 1.
    curve: float = 0.
    CONTROLS: ClassVar = SpatialParameters.CONTROLS + (
        Control('upper_width', 'Obere Halsbreite', 0.8, 1.2),
        Control('lower_width', 'Untere Halsbreite', 0.8, 1.2),
        Control('curve', 'Seitliche Wölbung', -0.08, 0.08),
    )
