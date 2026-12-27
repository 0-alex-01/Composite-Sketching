"""Compose backward sampling maps: F_next(x) = F_previous(G_next(x))."""
import numpy as np
from scipy.ndimage import map_coordinates
from PIL import Image
from src.warping.common.numerics import resample


def compose(reference, previous, roi, sx, sy, current):
    width,height=reference.size
    y,x=np.mgrid[:height,:width]
    if previous is None: previous=np.stack((x,y),axis=-1).astype(np.float32)
    field=previous.copy()
    left,top,right,bottom=map(int,roi)
    if sx.shape!=(bottom-top,right-left) or sy.shape!=sx.shape: raise ValueError('Ungültiges geometrisches Feld.')
    if not np.isfinite(sx).all() or not np.isfinite(sy).all(): raise ValueError('Nichtendliche Koordinaten.')
    if sx.min()<0 or sy.min()<0 or sx.max()>width-1 or sy.max()>height-1: raise ValueError('Feld verlässt das Bild.')
    for channel in range(2):
        field[top:bottom,left:right,channel]=map_coordinates(previous[...,channel],(sy,sx),order=1,prefilter=False,mode='nearest')
    active=(np.abs(sx-x[top:bottom,left:right])+np.abs(sy-y[top:bottom,left:right]))>1e-7
    result=np.asarray(current).copy()
    patch=field[top:bottom,left:right]
    result[top:bottom,left:right][active]=resample(np.asarray(reference),patch[...,0][active],patch[...,1][active])
    return Image.fromarray(result),field
