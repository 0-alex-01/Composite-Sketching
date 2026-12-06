"""Editable experimental support with explicit preservation of existing pixels."""
import numpy as np
from scipy import ndimage
from PIL import Image,ImageDraw,ImageFilter
from src.landmarks.mapping import EYES
from .geometry import class_mask

TASKS={
 'add_beard':dict(label='Bart hinzufügen',region='beard',operation='add_beard',mask='beard-create',prompt='A natural full beard covering cheeks, chin and jaw, connected to a moustache. Preserve the same face and lighting.'),
 'remove_beard':dict(label='Bart entfernen',region='beard',operation='remove_beard',mask='beard-detect',prompt='A clean-shaven face with natural skin texture. Preserve the same face, jaw and lips.'),
 'hairstyle':dict(label='Frisur neu gestalten',region='hair',operation='hairstyle',mask='hair',prompt='Long straight natural hair, realistic individual strands. Preserve the same face, hairline and lighting.'),
 'extend_hair':dict(label='Haare verlängern, bestehende Haare schützen',region='hair',operation='hairstyle',mask='extend-hair',prompt='Continue the existing hairstyle into the marked area with longer hair of the same color and texture. Natural connected strands, preserve the existing hair and face.'),
 'extend_brows':dict(label='Augenbrauenhaare verlängern, Bestand schützen',region='custom',operation='custom',mask='extend-brows',prompt='Extend the existing eyebrow hairs naturally into the marked area, same color and growth direction. Preserve the existing eyebrows, eyes and face.'),
 'add_glasses':dict(label='Brille hinzufügen (Augen geschützt)',region='custom',operation='add_glasses',mask='glasses-create',prompt='A portrait of the same person wearing clearly visible realistic eyeglasses. Two complete dark frames surrounding the eyes, a connecting nose bridge and temple arms, transparent lenses. Preserve the original eyes, gaze, identity and lighting.'),
 'remove_glasses':dict(label='Brille entfernen',region='custom',operation='remove_glasses',mask='glasses-detect',prompt='A face without eyeglasses, natural unobstructed eyes and skin. Preserve the same person, eye shape and lighting.'),
 'add_hat':dict(label='Hut hinzufügen (Fläche zeichnen)',region='custom',operation='custom',mask='manual',prompt='A realistic dark felt hat in the marked area, natural lighting and perspective. Preserve the same person.'),
 'remove_hat':dict(label='Hut entfernen',region='custom',operation='custom',mask='hat-detect',prompt='Natural hair in the marked area, no hat or headwear. Preserve the same face and photographic style.'),
 'scar':dict(label='Narbe hinzufügen (Ort zeichnen)',region='custom',operation='custom',mask='manual',prompt='A subtle healed linear scar inside the marked area, natural skin texture. Preserve the same face and lighting.'),
 'remove_feature':dict(label='Merkmal entfernen (Fläche zeichnen)',region='custom',operation='custom',mask='manual',prompt='Natural consistent skin texture in the marked area. Preserve the same person, surrounding features and lighting.'),
}
TASKS['add_glasses']['note']='Breite Rahmenfläche mit ausgesparten Augen. Erst die passende Maske neu vorbereiten und prüfen. Der Prompt vergrößert die freigegebene Fläche nicht.'
TASKS['remove_glasses']['note']='Entfernen rekonstruiert verdeckte Haut und eventuell Augen. Vollständige Entfernung und exakt unveränderte verdeckte Augen sind nicht gleichzeitig garantiert; Maske und Differenz besonders prüfen.'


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


def glasses_support(points,size,*,return_protected=False):
    p=np.asarray(points,dtype=float);mask=Image.new('L',size);draw=ImageDraw.Draw(mask)
    if p.shape!=(478,2) or not np.isfinite(p).all():raise ValueError('478 gültige Gesichtspunkte erforderlich.')
    protected=Image.new('L',size);eye_draw=ImageDraw.Draw(protected)
    boxes=[]
    for upper,lower,_,_ in EYES:
        eye=p[upper+list(reversed(lower))];x0,y0=eye.min(axis=0);x1,y1=eye.max(axis=0)
        w=x1-x0
        if w<4:raise ValueError('Keine brauchbare Augenkontur für den Brillenschutz.')
        # A broad frame/skin support survives the latent downsampling. It is
        # free space for the model, not an instruction to draw a fixed frame.
        box=(x0-w*.32,y0-w*.32,x1+w*.32,y1+w*.32);boxes.append(box)
        draw.ellipse(box,fill=255)
        eye_draw.polygon([tuple(point) for point in eye],fill=255)
    boxes.sort();a,b=boxes
    thickness=max(5,round(min(a[2]-a[0],b[2]-b[0])*.17))
    cy_a=(a[1]+a[3])/2;cy_b=(b[1]+b[3])/2
    draw.line([(a[2]-thickness,cy_a),(b[0]+thickness,cy_b)],fill=255,width=thickness)
    arm=max(a[2]-a[0],b[2]-b[0])*.25
    draw.line([(a[0]-arm,cy_a-thickness/2),(a[0]+thickness,cy_a)],fill=255,width=thickness)
    draw.line([(b[2]-thickness,cy_b),(b[2]+arm,cy_b-thickness/2)],fill=255,width=thickness)
    protected=protected.filter(ImageFilter.MaxFilter(3))
    mask=Image.fromarray(np.where(np.asarray(protected)>0,0,np.asarray(mask)).astype('uint8'))
    return (mask,protected) if return_protected else mask
