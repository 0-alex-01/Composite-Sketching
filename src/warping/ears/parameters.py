"""Paired ear controls; protrusion is only a 2-D silhouette approximation."""
from dataclasses import dataclass
from typing import ClassVar
from ..common.model import Control, NumericParameters


@dataclass(frozen=True)
class EarParameters(NumericParameters):
    size: float = 1.
    width: float = 1.
    height: float = 1.
    upper_width: float = 1.
    lobe_size: float = 1.
    lobe_length: float = 1.
    protrusion: float = 0.
    spacing: float = 0.
    tilt_deg: float = 0.
    shift_x: float = 0.
    shift_y: float = 0.
    upper_height: float = 1.
    lobe_shift: float = 0.
    CONTROLS: ClassVar = (
        Control('size', 'Gesamtgröße', .65, 1.4), Control('width', 'Breite', .6, 1.5),
        Control('height', 'Höhe', .65, 1.4), Control('upper_width', 'Obere Ohrbreite', .65, 1.4),
        Control('lobe_size', 'Läppchen-Größe', .6, 1.5), Control('lobe_length', 'Läppchen-Länge', .6, 1.5),
        Control('protrusion', 'Seitliche Ausladung (2D)', -.25, .25),
        Control('spacing', 'Abstand (px/Ohr)', -.2, .2, 'px'),
        Control('tilt_deg', 'Drehung (Grad)', -25, 25),
        Control('shift_x', 'X (px)', -.25, .25, 'px'), Control('shift_y', 'Y (px)', -.25, .25, 'px'),
        Control('upper_height', 'Oberer Ohrrand Höhe', .8, 1.2),
        Control('lobe_shift', 'Läppchen seitlich', -.08, .08))
