"""Visible ear contour proposals from semantic parsing, requiring visual review."""
import numpy as np
from scipy import ndimage
from ..common.model import validate_region
from .model import SPEC as EARS

def class_mask(labels, names, wanted):
    return np.isin(np.asarray(labels), [i for i, name in enumerate(names) if name in wanted])

def ear_regions(labels,names,size,center_x):
    ears=class_mask(labels,names,('lr','rr'))
    components,count=ndimage.label(ears)
    candidates={}
    for label in range(1,count+1):
        region=components==label;yy,xx=np.nonzero(region)
        if len(xx)<max(30,size[0]*size[1]*.00003):continue
        side='image-left' if float(np.mean(xx))<center_x else 'image-right'
        if side not in candidates or len(xx)>candidates[side][0]:candidates[side]=(len(xx),region)
    result={};failures={}
    for side,(_,region) in candidates.items():
        boundary=region & ~ndimage.binary_erosion(region)
        yy,xx=np.nonzero(boundary);cloud=np.column_stack([xx,yy]).astype(float)
        center=np.mean(cloud,axis=0);offset=cloud-center
        if side=='image-left':offset[:,0]*=-1
        angles=np.arctan2(offset[:,1],offset[:,0]);radius=np.linalg.norm(offset,axis=1)
        points=[]
        for angle in np.deg2rad([-90,-45,0,45,90,135,180,225]):
            diff=np.abs(np.angle(np.exp(1j*(angles-angle))))
            eligible=np.flatnonzero(diff<=np.pi/8)
            index=eligible[np.argmax(radius[eligible])] if len(eligible) else int(np.argmin(diff))
            points.append(cloud[index].tolist())
        item=dict(points=points,support_scale=1.,annotation_source='experimental-semantic-ear-contour-v1')
        try:validate_region(item,EARS,size);result[side]=item
        except ValueError as error:failures[side]=str(error)
    if not result:raise ValueError('Keine brauchbare sichtbare Ohrkontur erkannt. Verdeckte Ohren werden nicht ergänzt; anderes Bild oder manuelle Punkte verwenden.')
    return result,dict(notes=['Ohrkontur aus FaRL, keine trainierten anatomischen Ohrlandmarken.',
        'Tragus und Läppchenansatz sind geometrische Vorschläge und müssen geprüft/korrigiert werden.'],failures=failures)

