"""Reviewed contour estimates from existing face mesh and semantic parsing."""
import numpy as np
from scipy import ndimage
from src.warping.common.model import validate_region
from src.warping.face.model import SPEC as FACE
from src.warping.ears.model import SPEC as EARS

FEATURES={'chin':('Kinn',FACE,('chin_width','chin_length','chin_shift','chin_roundness')),
          'cheeks':('Wangen',FACE,('cheek_width','cheekbone_definition')),
          'forehead':('Stirn / segmentierter Haaransatz',FACE,('forehead_width','forehead_height')),
          'ears':('Ohren',EARS,('size','width','height','protrusion','lobe_length','spacing'))}


def class_mask(labels,names,wanted):
    return np.isin(np.asarray(labels),[i for i,name in enumerate(names) if name in wanted])


def face_regions(points,size,*,labels=None,names=(),require_hairline=False):
    p=np.asarray(points,dtype=float)
    if p.shape!=(478,2) or not np.isfinite(p).all():raise ValueError('478 gültige Gesichtspunkte erforderlich.')
    contour=p[[10,54,127,234,172,176,152,400,397,454,356,284]].copy()
    if contour[3,0]>contour[9,0]:contour=contour[[0,11,10,9,8,7,6,5,4,3,2,1]]
    notes=['Mesh-Kontur ist eine 2D-Schätzung. Pose, Verdeckung und Kiefer visuell prüfen.']
    if labels is not None:
        hair=class_mask(labels,names,('hair',));skin=class_mask(labels,names,('face','skin'))
        border=hair & ndimage.binary_dilation(skin,iterations=2)
        yy,xx=np.nonzero(border)
        brow_y=float(np.mean(p[[70,300],1]));height=float(p[152,1]-p[10,1])
        face_width=float(np.linalg.norm(p[234]-p[454]))
        plausible=(yy<brow_y)&(yy>p[10,1]-height*.4)
        line=[]
        for index in (0,1,11):
            take=plausible & (np.abs(xx-contour[index,0])<max(3,face_width*.055))
            if take.sum()<3:raise ValueError('Kein durchgehender Haar-/Hautübergang für die Stirn. Haarmaske oder Punkte manuell prüfen; kein erfundener Haaransatz.')
            selected=np.column_stack([xx[take],yy[take]])
            # Lower hair/skin interface, excluding stray hair above the hairline.
            selected=selected[selected[:,1]>=np.percentile(selected[:,1],65)]
            line.append(np.median(selected,axis=0))
        contour[[0,1,11]]=line
        notes.append('Haaransatz aus Kontakt Haar-Klasse / Gesichtsklasse; Pony oder Hut kann ihn verdecken.')
    elif require_hairline:
        raise ValueError('Stirn benötigt Haarsegmentierung; Mesh-Stirn ist kein Haaransatz.')
    else:notes.append('Oberer Meshpunkt dient nur als feste Stütze, nicht als erkannter Haaransatz.')
    region=dict(points=contour.tolist(),support_scale=1.,annotation_source='experimental-mesh-and-hair-v1')
    validate_region(region,FACE,size)
    return {'face':region},dict(hairline_segmented=labels is not None,notes=notes)


from src.warping.ears.detection import ear_regions

def protection(points):
    p=np.asarray(points)
    groups=([33,160,158,133,153,144],[263,387,385,362,380,373],
            [168,98,2,327],[61,40,0,270,291,321,17,91])
    return [p[list(ids)].tolist() for ids in groups]


def controls(feature,regions):
    _,spec,allowed=FEATURES[feature]
    extent=min(float(np.ptp(np.asarray(region['points']),axis=0).max()) for region in regions.values())
    neutral=spec.parameter_type().to_dict()
    return [dict(name=c.name,label=c.label,low=c.low*(extent if c.unit=='px' else 1),
        high=c.high*(extent if c.unit=='px' else 1),neutral=neutral[c.name])
        for c in spec.parameter_type.CONTROLS if c.name in allowed]
