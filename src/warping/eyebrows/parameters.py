"""Numeric controls for eyebrows; factors neutral at 1, offsets at 0."""
from dataclasses import dataclass
from typing import ClassVar
from ..common.model import SpatialParameters, Control

@dataclass(frozen=True)
class BrowParameters(SpatialParameters):
    arch: float = 0.
    arch_position: float = 0.
    inner_lift: float = 0.
    outer_lift: float = 0.
    inner_thickness: float = 1.
    tail_thickness: float = 1.
    CONTROLS: ClassVar = tuple(Control(c.name, 'Dicke' if c.name == 'height' else
                                       ('Länge' if c.name == 'width' else c.label), c.low, c.high, c.unit)
                               for c in SpatialParameters.CONTROLS) + (
        Control('arch', 'Bogenhöhe', -0.08, 0.08),
        Control('arch_position', 'Bogenspitze versetzen', -0.08, 0.08),
        Control('inner_lift', 'Inneren Ansatz heben', -0.06, 0.06),
        Control('outer_lift', 'Äußeres Ende heben', -0.06, 0.06),
        Control('inner_thickness', 'Dicke innen', 0.8, 1.2),
        Control('tail_thickness', 'Dicke außen', 0.8, 1.2),
    )
