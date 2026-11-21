"""Subset of the shared lip geometry controls."""
from dataclasses import dataclass
from typing import ClassVar
from ..common.model import NumericParameters
from ..lips.parameters import LipParameters

@dataclass(frozen=True)
class LowerLipParameters(NumericParameters):
    lower_thickness: float = 1.
    lower_center_fullness: float = 1.
    left_fullness: float = 1.
    right_fullness: float = 1.
    CONTROLS: ClassVar = tuple(c for c in LipParameters.CONTROLS if c.name in (
        'lower_thickness', 'lower_center_fullness', 'left_fullness', 'right_fullness',))
