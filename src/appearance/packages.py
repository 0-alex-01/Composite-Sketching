"""Small, hash-bound exchange packages for manual GPU tests, without extraction."""
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from .colors import number
from .service import digest, read_image, read_mask
import base64

MODEL_ID = 'diffusers/stable-diffusion-xl-1.0-inpainting-0.1'
PREPARATION_VERSION = 4
PRESETS = {
    'remove_beard':'A clean-shaven face with natural skin texture. Preserve the same jaw shape, lips, facial features, lighting and photographic style.',
    'add_beard':'A dense full beard covering both cheeks, the chin and jaw, connected to a natural moustache. Visible realistic individual facial hairs, natural beard texture. Preserve the same person, facial features, lips, jaw shape, lighting and photographic style.',
    'add_moustache':'A natural realistic moustache above the upper lip, individual facial hairs. Keep the chin and cheeks clean-shaven. Preserve the lips, nose, facial features, lighting and photographic style.',
    'add_glasses':'Realistic visible eyeglasses with two complete frames, a nose bridge and temple arms. Preserve the original eyes, gaze, identity and lighting.',
    'remove_glasses':'The same face without eyeglasses. Natural eyes and skin, preserve identity and lighting.',
    'hairstyle':'Short naturally textured brown hair, realistic individual strands. Preserve the face, forehead shape, lighting and photographic style.',
    'custom':'',
}
DEFAULT_NEGATIVE = 'different person, changed facial features, distorted face, blurry, waxy skin, artifacts'


def parameters(options):
    if not isinstance(options, dict) or set(options) - {'seed','steps','guidance','strength','max_side'}:
        raise ValueError('Unbekannte Inpainting-Parameter.')
    seed, steps, max_side = options.get('seed',42), options.get('steps',25), options.get('max_side',1024)
    if type(seed) is not int or not 0 <= seed <= 2**32-1:raise ValueError('Seed muss eine ganze Zahl von 0 bis 4294967295 sein.')
    if type(steps) is not int or not 10 <= steps <= 60:raise ValueError('10 bis 60 Schritte auswählen.')
    if type(max_side) is not int or max_side not in (512,768,1024):raise ValueError('Auflösung 512, 768 oder 1024 auswählen.')
    return dict(seed=seed,steps=steps,max_side=max_side,
        guidance=number(options.get('guidance',7.5),1,15,'Textbindung'),
        strength=number(options.get('strength',.99),.1,.99,'Neugenerierungsstärke'))


def request_for(image,mask,region,operation,prompt,options=None,negative_prompt=DEFAULT_NEGATIVE):
    if region not in ('hair','beard','skin','iris','custom') or operation not in PRESETS:
        raise ValueError('Unbekannter Inpainting-Bereich oder Auftrag.')
    if operation in ('remove_beard','add_beard','add_moustache') and region != 'beard':
        raise ValueError('Für einen Bartauftrag zuerst den Bereich Bart wählen und markieren.')
    if operation == 'hairstyle' and region != 'hair':raise ValueError('Für eine Frisur den Bereich Haare wählen.')
    if operation in ('add_glasses','remove_glasses') and region != 'custom':
        raise ValueError('Brillenaufträge benötigen den freien Maskenbereich.')
    if not isinstance(prompt,str) or not 1 <= len(prompt.strip()) <= 2000:
        raise ValueError('Eine Bildbeschreibung mit 1 bis 2000 Zeichen angeben.')
    if not isinstance(negative_prompt,str) or len(negative_prompt)>1000:raise ValueError('Negativbeschreibung zu lang.')
    return dict(schema_version=1,type='appearance_inpaint',backend='sdxl-inpaint',model_id=MODEL_ID,
        region=region,operation=operation,prompt=prompt.strip(),negative_prompt=negative_prompt,
        parameters=parameters({} if options is None else options),image_sha256=digest(image),mask_sha256=digest(mask))


def write_request(path,image,mask,request):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with ZipFile(path,'w',ZIP_DEFLATED) as archive:
        for name,picture in (('image.png',image),('mask.png',mask)):
            stream=BytesIO();picture.save(stream,format='PNG');archive.writestr(name,stream.getvalue())
        archive.writestr('request.json',json.dumps(request,ensure_ascii=False,indent=2,allow_nan=False))
    return path


def zip_members(source,required,optional=()):
    with ZipFile(source) as archive:
        names=archive.namelist()
        if len(names)!=len(set(names)) or not set(required)<=set(names):raise ValueError('Unvollständige oder doppelte ZIP-Einträge.')
        if len(names)>20 or sum(item.file_size for item in archive.infolist())>100_000_000:
            raise ValueError('ZIP-Datei enthält zu viele oder zu große Daten.')
        selected=set(required)|(set(optional)&set(names))
        for name in selected:
            if archive.getinfo(name).file_size>20_000_000:raise ValueError('ZIP-Eintrag größer als 20 MB.')
        if archive.getinfo('request.json').file_size>32_000:raise ValueError('Auftragsbeschreibung zu groß.')
        return {name:archive.read(name) for name in selected}


def load_request(source):
    data=zip_members(source,('image.png','mask.png','request.json'))
    image=read_image(data['image.png'])
    mask=read_mask(base64.b64encode(data['mask.png']).decode(),image.size)
    request=json.loads(data['request.json'])
    if not isinstance(request,dict):raise ValueError('Auftragsobjekt erwartet.')
    expected=request_for(image,mask,request.get('region'),request.get('operation'),request.get('prompt'),
        request.get('parameters'),request.get('negative_prompt',DEFAULT_NEGATIVE))
    if request!=expected:raise ValueError('Bild, Maske oder Auftragsformat passen nicht zusammen.')
    return image,mask,request
