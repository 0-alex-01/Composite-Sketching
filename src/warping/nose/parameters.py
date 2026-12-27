"""Serializable nose controls."""
from dataclasses import dataclass
from typing import ClassVar
from ..common.model import Control, NumericParameters


@dataclass(frozen=True)
class NoseParameters(NumericParameters):
    width: float = 1.
    height: float = 1.
    bridge_width: float = 1.
    alar_width: float = 1.
    tip_width: float = 1.
    tip_lift: float = 0.
    nostril_spacing: float = 1.
    nostril_lift: float = 0.
    tilt_deg: float = 0.
    shift_x: float = 0.
    shift_y: float = 0.
    left_alar_width: float = 1.
    right_alar_width: float = 1.
    left_alar_lift: float = 0.
    right_alar_lift: float = 0.
    tip_shift: float = 0.
    # Conservative semantic shortening; absolute height controls retain their meaning.
    SHORTENING_LEVELS: ClassVar = (.04, .08, .12)
    CONTROLS: ClassVar = (
        Control('width', 'Gesamtbreite', .65, 1.45), Control('height', 'Länge im Bild', .7, 1.4),
        Control('bridge_width', 'Nasenrücken-Breite', .65, 1.5),
        Control('alar_width', 'Nasenflügel-Breite', .65, 1.5),
        Control('tip_width', 'Spitzenbreite', .65, 1.5), Control('tip_lift', 'Spitze anheben', -.15, .15),
        Control('nostril_spacing', 'Nasenloch-Abstand', .7, 1.4),
        Control('nostril_lift', 'Nasenlöcher anheben', -.1, .1),
        Control('tilt_deg', 'Drehung (Grad)', -20, 20),
        Control('shift_x', 'X (px)', -.25, .25, 'px'), Control('shift_y', 'Y (px)', -.25, .25, 'px'),
        Control('left_alar_width', 'Flügelbreite bildlinks', .8, 1.2),
        Control('right_alar_width', 'Flügelbreite bildrechts', .8, 1.2),
        Control('left_alar_lift', 'Flügel bildlinks heben', -.06, .06),
        Control('right_alar_lift', 'Flügel bildrechts heben', -.06, .06),
        Control('tip_shift', 'Spitze seitlich', -.08, .08))
