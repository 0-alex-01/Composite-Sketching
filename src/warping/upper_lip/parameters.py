"""Subset of the shared lip geometry controls."""
from dataclasses import dataclass
from typing import ClassVar
from ..common.model import NumericParameters
from ..lips.parameters import LipParameters

@dataclass(frozen=True)
class UpperLipParameters(NumericParameters):
    upper_thickness: float = 1.
    upper_center_fullness: float = 1.
    left_fullness: float = 1.
    right_fullness: float = 1.
    cupid_lift: float = 0.
    cupid_width: float = 1.
    CONTROLS: ClassVar = tuple(c for c in LipParameters.CONTROLS if c.name in (
        'upper_thickness', 'upper_center_fullness', 'left_fullness', 'right_fullness', 'cupid_lift', 'cupid_width',))
