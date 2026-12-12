"""Independent upper/lower lip and mouth geometry."""
from dataclasses import dataclass
from typing import ClassVar
from ..common.model import Control, NumericParameters


@dataclass(frozen=True)
class LipParameters(NumericParameters):
    width: float = 1.
    thickness: float = 1.
    upper_thickness: float = 1.
    lower_thickness: float = 1.
    opening: float = 1.
    cupid_lift: float = 0.
    cupid_width: float = 1.
    corner_lift: float = 0.
    left_lift: float = 0.
    right_lift: float = 0.
    tilt_deg: float = 0.
    shift_x: float = 0.
    shift_y: float = 0.
    upper_center_fullness: float = 1.
    lower_center_fullness: float = 1.
    left_fullness: float = 1.
    right_fullness: float = 1.
    CONTROLS: ClassVar = (
        Control('width', 'Mundbreite', .65, 1.4),
        Control('thickness', 'Beide Lippen voller / dünner', .5, 1.65),
        Control('upper_thickness', 'Oberlippen-Dicke', .5, 1.65),
        Control('lower_thickness', 'Unterlippen-Dicke', .5, 1.65),
        Control('opening', 'Vorhandenen Spalt skalieren', .5, 1.6),
        Control('cupid_lift', 'Amorbogen anheben', -.15, .15),
        Control('cupid_width', 'Amorbogen-Breite', .6, 1.5),
        Control('corner_lift', 'Beide Mundwinkel', -.08, .08),
        Control('left_lift', 'Bildlinker Mundwinkel', -.08, .08),
        Control('right_lift', 'Bildrechter Mundwinkel', -.08, .08),
        Control('tilt_deg', 'Drehung (Grad)', -15, 15),
        Control('shift_x', 'X (px)', -.2, .2, 'px'), Control('shift_y', 'Y (px)', -.2, .2, 'px'),
        Control('upper_center_fullness', 'Fülle Oberlippe Mitte', .8, 1.2),
        Control('lower_center_fullness', 'Fülle Unterlippe Mitte', .8, 1.2),
        Control('left_fullness', 'Lippenfülle bildlinks', .8, 1.2),
        Control('right_fullness', 'Lippenfülle bildrechts', .8, 1.2))
