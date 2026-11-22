"""Subset of the shared lip geometry controls."""
from dataclasses import dataclass
from typing import ClassVar
from ..common.model import NumericParameters
from ..lips.parameters import LipParameters

@dataclass(frozen=True)
class MouthParameters(NumericParameters):
    opening: float = 1.
    width: float = 1.
    corner_lift: float = 0.
    left_lift: float = 0.
    right_lift: float = 0.
    tilt_deg: float = 0.
    shift_x: float = 0.
    shift_y: float = 0.
    CONTROLS: ClassVar = tuple(c for c in LipParameters.CONTROLS if c.name in (
        'opening', 'width', 'corner_lift', 'left_lift', 'right_lift', 'tilt_deg', 'shift_x', 'shift_y',))
