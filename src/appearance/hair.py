"""Reviewed hair support for bounded hairstyles; protects the facial silhouette."""
import numpy as np
from scipy import ndimage
from PIL import Image,ImageDraw


def hairstyle_mask(labels,names,points,size,style):
    from src.face_actions.contract import HAIRSTYLES
    if style not in HAIRSTYLES:raise ValueError('Unbekannte Frisur.')
    labels=np.asarray(labels)
    points=np.asarray(points,dtype=float)
    if labels.shape!=size[::-1] or points.shape!=(478,2):raise ValueError('Haarsegmentierung passt nicht zum Bild.')
    hair=np.isin(labels,[i for i,name in enumerate(names) if name=='hair'])
    if hair.sum()<max(16,labels.size*.001):raise ValueError('Keine ausreichend sichtbaren Haare erkannt. Frisur benötigt eine geprüfte Haarmaske.')
    width=float(np.linalg.norm(points[234]-points[454]))
    expanded=ndimage.binary_dilation(hair,iterations=max(2,round(width*.05)))
    if style=='long':
        # Side corridors allow new long hair rather than merely repainting an
        # unchanged short-hair mask. They deliberately authorize background /
        # shoulder changes, so the browser always requires visual confirmation.
        yy,xx=np.mgrid[:size[1],:size[0]]
        left,right=sorted([points[234,0],points[454,0]])
        lower=min(size[1]-1,points[152,1]+width*.45)
        upper=float(points[10,1])
        sides=((xx>left-width*.30)&(xx<left+width*.10))|((xx>right-width*.10)&(xx<right+width*.30))
        expanded |= sides & (yy>=upper) & (yy<=lower)
    face=Image.new('L',size)
    contour=points[[10,54,127,234,172,176,152,400,397,454,356,284]]
    ImageDraw.Draw(face).polygon([tuple(point) for point in contour],fill=255)
    # Keep all face pixels, plus a small safety margin, exact. Existing hair
    # inside this polygon is excluded too; no invented bangs/forehead changes.
    protected=ndimage.binary_dilation(np.asarray(face)>0,iterations=max(1,round(width*.012)))
    protected |= np.isin(labels,[i for i,name in enumerate(names) if name in ('lr','rr','hat')])
    support=expanded & ~protected
    from .masks import feather_inside,validate_mask
    mask=feather_inside(Image.fromarray(support.astype('uint8')*255),2)
    return validate_mask(mask,size)
