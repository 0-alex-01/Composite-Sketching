"""Numeric controls for face; factors neutral at 1, offsets at 0."""
from dataclasses import dataclass
from typing import ClassVar
from ..common.model import SpatialParameters, Control

@dataclass(frozen=True)
class FaceParameters(SpatialParameters):
    forehead_width: float = 1.
    temple_width: float = 1.
    cheek_width: float = 1.
    jaw_width: float = 1.
    chin_width: float = 1.
    chin_length: float = 0.
    chin_shift: float = 0.
    left_width: float = 1.
    right_width: float = 1.
    jaw_angularity: float = 0.
    chin_roundness: float = 0.
    chin_angularity: float = 0.
    cheekbone_definition: float = 0.
    forehead_height: float = 0.
    CONTROLS: ClassVar = SpatialParameters.CONTROLS + (
        Control('forehead_width', 'Stirnbreite', 0.85, 1.15),
        Control('temple_width', 'Schläfenbreite', 0.85, 1.15),
        Control('cheek_width', 'Wangenbreite', 0.85, 1.15),
        Control('jaw_width', 'Kieferbreite', 0.85, 1.15),
        Control('chin_width', 'Kinnbreite', 0.8, 1.2),
        Control('chin_length', 'Kinnlänge', -0.08, 0.08),
        Control('chin_shift', 'Kinnversatz', -0.06, 0.06),
        Control('left_width', 'Bildlinke Breite', 0.9, 1.1),
        Control('right_width', 'Bildrechte Breite', 0.9, 1.1),
        Control('jaw_angularity', 'Kieferkontur kantiger / weicher (2D)', -.08, .08),
        Control('chin_roundness', 'Kinn runder / spitzer (2D)', -.06, .06),
        Control('chin_angularity', 'Kinnunterkante kantiger / weicher (2D)', -.06, .06),
        Control('cheekbone_definition', 'Wangenknochen ausgeprägter / weicher (2D)', -.06, .06),
        Control('forehead_height', 'Stirn höher / niedriger (segmentierter Haaransatz)', -.06, .06),
    )
