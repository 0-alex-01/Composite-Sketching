"""Bound input/raw-output artifacts; diagnostics never grant edit permission."""
from io import BytesIO
import numpy as np
from PIL import Image

FILES=('model_output.png','raw_candidate.png','inference_image.png','inference_mask.png')
VERSION=1


def manifest(images):
    from .service import digest
    if set(images)!=set(FILES):raise ValueError('Vollständige Modelldiagnose erforderlich.')
    return dict(schema_version=VERSION,files={name:dict(size=list(image.size),mode=image.mode,
        sha256=digest(image)) for name,image in images.items()})


def validate(images,description,baseline,mask,result,request):
    """Check every claimed artifact and independently reconstruct the composite."""
    if manifest(images)!=description:raise ValueError('Rohbild-Diagnose stimmt nicht mit ihrem Manifest überein.')
    candidate=images['raw_candidate.png'];native=images['model_output.png']
    if candidate.size!=baseline.size or candidate.mode!='RGB':raise ValueError('Modellvorschlag hat falsche Bildgröße oder Farbe.')
    if result.size!=baseline.size or np.any(np.any(np.asarray(result)!=np.asarray(baseline),axis=2)&(np.asarray(mask)==0)):
        raise ValueError('Ergebnis verletzt den Schutz außerhalb der Maske.')
    size=request.get('inference_size');content_size=request.get('inference_content_size');crop=request.get('inference_crop')
    if (not isinstance(size,list) or len(size)!=2 or any(type(v) is not int or not 64<=v<=1024 for v in size)
        or list(native.size)!=size or images['inference_image.png'].size!=native.size
        or images['inference_mask.png'].size!=native.size or native.mode!='RGB'
        or images['inference_image.png'].mode!='RGB' or images['inference_mask.png'].mode!='L'):
        raise ValueError('Ungültige Modell-Ein-/Ausgabegröße in der Diagnose.')
    if (not isinstance(content_size,list) or len(content_size)!=2 or
        any(type(v) is not int or not 1<=v<=size[i] for i,v in enumerate(content_size)) or
        not isinstance(crop,list) or len(crop)!=4 or any(type(v) is not int for v in crop) or
        not 0<=crop[0]<crop[2]<=baseline.width or not 0<=crop[1]<crop[3]<=baseline.height):
        raise ValueError('Ungültiger Modell-Ausschnitt in der Diagnose.')
    generated=native.crop((0,0,*content_size)).resize((crop[2]-crop[0],crop[3]-crop[1]),Image.Resampling.LANCZOS)
    expected=baseline.copy();expected.paste(generated,crop[:2])
    if expected.tobytes()!=candidate.tobytes():raise ValueError('Rohbild und ausgerichteter Modellvorschlag passen nicht zusammen.')
    if Image.composite(candidate,baseline,mask).tobytes()!=result.tobytes():
        raise ValueError('Endergebnis entspricht nicht der Überblendung aus Rohbild und freigegebener Maske.')
    # Verify the displayed inputs too: no unrelated mask or source may be
    # presented as the model's actual input. Padding is black and unauthorized.
    prepared=Image.new('RGB',native.size)
    prepared.paste(baseline.crop(crop).resize(content_size,Image.Resampling.LANCZOS))
    prepared_mask=Image.new('L',native.size)
    binary=Image.fromarray((np.asarray(mask.crop(crop))>0).astype('uint8')*255)
    prepared_mask.paste(binary.resize(content_size,Image.Resampling.NEAREST))
    if prepared.tobytes()!=images['inference_image.png'].tobytes() or prepared_mask.tobytes()!=images['inference_mask.png'].tobytes():
        raise ValueError('Angezeigte Modelleingaben passen nicht zum Bildauftrag.')


def read(data,request,baseline,mask,result):
    description=request.get('diagnostics');present=set(data)&set(FILES)
    if description is None and not present:return None  # Older results remain usable.
    if description is None or present!=set(FILES):raise ValueError('Unvollständige Rohbild-Diagnose; nichts übernommen.')
    images={}
    for name in FILES:
        with Image.open(BytesIO(data[name])) as opened:
            if opened.format!='PNG' or opened.width*opened.height>8_000_000 or getattr(opened,'n_frames',1)!=1:
                raise ValueError('Ungültiges Diagnosebild.')
            images[name]=opened.copy()
    validate(images,description,baseline,mask,result,request)
    return images


def metrics(images,baseline,mask,result):
    before=np.asarray(baseline).astype('int16');raw=np.asarray(images['raw_candidate.png']).astype('int16')
    final=np.asarray(result).astype('int16');changed=np.any(raw!=before,axis=2);values=np.asarray(mask)
    return dict(available=True,schema_version=VERSION,files=list(FILES),
        raw_changed_pixels=int(changed.sum()),raw_changed_outside_mask=int((changed&(values==0)).sum()),
        compositing_changed_pixels=int(np.any(final!=raw,axis=2).sum()),
        soft_mask_pixels=int(((values>0)&(values<255)).sum()),
        raw_max_channel_delta=int(np.abs(raw-before).max()))
