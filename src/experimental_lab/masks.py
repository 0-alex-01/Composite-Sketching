"""Editable experimental support with explicit preservation of existing pixels."""
import numpy as np
from scipy import ndimage
from PIL import Image,ImageDraw
from .geometry import class_mask

TASKS={
 'add_beard':dict(label='Bart hinzufügen',region='beard',operation='add_beard',mask='beard-create',prompt='A natural full beard covering cheeks, chin and jaw, connected to a moustache. Preserve the same face and lighting.'),
 'remove_beard':dict(label='Bart entfernen',region='beard',operation='remove_beard',mask='beard-detect',prompt='A clean-shaven face with natural skin texture. Preserve the same face, jaw and lips.'),
 'hairstyle':dict(label='Frisur neu gestalten',region='hair',operation='hairstyle',mask='hair',prompt='Long straight natural hair, realistic individual strands. Preserve the same face, hairline and lighting.'),
 'extend_hair':dict(label='Haare verlängern, bestehende Haare schützen',region='hair',operation='hairstyle',mask='extend-hair',prompt='Continue the existing hairstyle into the marked area with longer hair of the same color and texture. Natural connected strands, preserve the existing hair and face.'),
 'extend_brows':dict(label='Augenbrauenhaare verlängern, Bestand schützen',region='custom',operation='custom',mask='extend-brows',prompt='Extend the existing eyebrow hairs naturally into the marked area, same color and growth direction. Preserve the existing eyebrows, eyes and face.'),
 'add_glasses':dict(label='Brille hinzufügen',region='custom',operation='custom',mask='glasses-create',prompt='Natural realistic thin round eyeglasses with subtle lenses. Preserve the eyes, identity and facial features.'),
 'remove_glasses':dict(label='Brille entfernen',region='custom',operation='custom',mask='glasses-detect',prompt='A face without eyeglasses, natural unobstructed eyes and skin. Preserve the same person, eye shape and lighting.'),
 'add_hat':dict(label='Hut hinzufügen (Fläche zeichnen)',region='custom',operation='custom',mask='manual',prompt='A realistic dark felt hat in the marked area, natural lighting and perspective. Preserve the same person.'),
 'remove_hat':dict(label='Hut entfernen',region='custom',operation='custom',mask='hat-detect',prompt='Natural hair in the marked area, no hat or headwear. Preserve the same face and photographic style.'),
 'scar':dict(label='Narbe hinzufügen (Ort zeichnen)',region='custom',operation='custom',mask='manual',prompt='A subtle healed linear scar inside the marked area, natural skin texture. Preserve the same face and lighting.'),
 'remove_feature':dict(label='Merkmal entfernen (Fläche zeichnen)',region='custom',operation='custom',mask='manual',prompt='Natural consistent skin texture in the marked area. Preserve the same person, surrounding features and lighting.'),
}


def support(labels,names,size,kind,*,reach=40,side='all',center_x=None):
    if type(reach) is not int or not 1<=reach<=256:raise ValueError('Erweiterung: 1 bis 256 Pixel.')
    if side not in ('all','image-left','image-right'):raise ValueError('Ungültige Bildseite.')
    labels=np.asarray(labels)
    if labels.shape!=(size[1],size[0]):raise ValueError('Segmentierung und Arbeitsbild passen nicht zusammen.')
    protected=np.zeros(labels.shape,dtype=bool)
    if kind in ('extend-hair','extend-brows'):
        original=class_mask(labels,names,('hair',) if kind=='extend-hair' else ('rb','lb'))
        if not original.any():raise ValueError('Keine vorhandenen Haare für eine geschützte Verlängerung erkannt.')
        protected=original.copy()
        selected=original.copy()
        if kind=='extend-brows' and side!='all':
            split=size[0]/2 if center_x is None else float(center_x)
            if not np.isfinite(split) or not 0<=split<size[0]:raise ValueError('Ungültige Gesichtsmitte.')
            selected[:]=False
            components,count=ndimage.label(original)
            for index in range(1,count+1):
                component=components==index;_,xx=np.nonzero(component)
                if (float(xx.mean())<split-size[0]*.01 if side=='image-left' else float(xx.mean())>split+size[0]*.01):selected|=component
            if not selected.any():raise ValueError('Auf der gewählten Bildseite fehlen erkannte Augenbrauen.')
        radius=reach if kind=='extend-hair' else min(reach,32)
        grown=ndimage.distance_transform_edt(~selected)<=radius
        if kind=='extend-hair':
            yy,_=np.nonzero(selected);grown[:round(float(np.percentile(yy,35)))]=False
        forbidden=class_mask(labels,names,('face','skin','re','le','nose','imouth','llip','ulip','lr','rr') if kind=='extend-hair' else ('re','le','nose','imouth','llip','ulip','hair'))
        editable=grown & ~protected & ~forbidden
    elif kind in ('glasses-detect','hat-detect','hair'):
        editable=class_mask(labels,names,{'glasses-detect':('eyeg',),'hat-detect':('hat',),'hair':('hair',)}[kind])
        if not editable.any():raise ValueError('Das Merkmal wurde nicht erkannt. Maske manuell zeichnen; kein automatischer Ersatztreffer.')
        editable=ndimage.binary_dilation(editable,iterations=2)
    else:raise ValueError('Für diese Aufgabe eine Fläche zeichnen oder den passenden Detektor verwenden.')
    if not editable.any():raise ValueError('Keine freie Erweiterungsfläche. Ausschnitt, Segmentierung und Erweiterung prüfen.')
    return Image.fromarray(editable.astype('uint8')*255),Image.fromarray(protected.astype('uint8')*255)


def glasses_support(points,size):
    p=np.asarray(points,dtype=float);mask=Image.new('L',size);draw=ImageDraw.Draw(mask)
    boxes=[]
    for ids in ([33,133,159,145],[362,263,386,374]):
        eye=p[ids];x0,y0=eye.min(axis=0);x1,y1=eye.max(axis=0)
        w,h=x1-x0,max(8,y1-y0);pad=w*.22
        box=(x0-pad,y0-h*.7,x1+pad,y1+h*.7);boxes.append(box)
        draw.ellipse(box,outline=255,width=max(4,round(w*.15)))
    boxes.sort();a,b=boxes
    draw.line([(a[2]-2,(a[1]+a[3])/2),(b[0]+2,(b[1]+b[3])/2)],fill=255,width=max(4,round((a[2]-a[0])*.13)))
    return mask
