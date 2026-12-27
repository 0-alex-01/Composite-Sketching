"""Independent manual jobs, previews and reproducible image/mask artifacts."""
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
import json
import secrets
from pathlib import Path
import threading
import time
import traceback
from uuid import uuid4
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from PIL import Image, ImageOps

from .colors import recolor
from .masks import MaskProvider, REGIONS, validate_mask


def digest(image):
    return hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()


def read_image(content):
    if len(content) > 20_000_000:
        raise ValueError('Maximal 20 MB pro Bild.')
    with Image.open(BytesIO(content)) as opened:
        if opened.width * opened.height > 8_000_000:
            raise ValueError('Maximal 8 Millionen Pixel; Bild bitte vorher verkleinern.')
        if getattr(opened, 'n_frames', 1) != 1:
            raise ValueError('Ein einzelnes Standbild auswählen.')
        return ImageOps.exif_transpose(opened).convert('RGB')


def read_mask(encoded, size):
    if isinstance(encoded, dict):
        if set(encoded) != {'encoding', 'width', 'height', 'data'} or encoded['encoding'] != 'gray8':
            raise ValueError('Unbekanntes Maskenformat; aktuelle Browserseite neu laden.')
        if any(type(encoded[key]) is not int for key in ('width', 'height')) or (encoded['width'], encoded['height']) != size:
            raise ValueError('Maske und Arbeitsbild müssen dieselbe Größe haben.')
        if not isinstance(encoded['data'], str) or len(encoded['data']) > 12_000_000:
            raise ValueError('Ungültige oder zu große Graustufenmaske.')
        values = base64.b64decode(encoded['data'], validate=True)
        if len(values) != size[0] * size[1]:
            raise ValueError('Unvollständige Graustufenmaske.')
        return validate_mask(Image.frombytes('L', size, values), size)
    if not isinstance(encoded, str):
        raise ValueError('Eine PNG-Maske ist erforderlich.')
    data = base64.b64decode(encoded.split(',')[-1], validate=True)
    if len(data) > 12_000_000:
        raise ValueError('Maskendatei zu groß.')
    with Image.open(BytesIO(data)) as opened:
        if opened.size != size or opened.format != 'PNG':
            raise ValueError('Die PNG-Maske muss dieselbe Größe wie das Bild haben.')
        if opened.mode in ('RGB', 'RGBA'):
            rgba = np.asarray(opened.convert('RGBA'))
            if np.any(rgba[..., 0] != rgba[..., 1]) or np.any(rgba[..., 1] != rgba[..., 2]):
                raise ValueError('Schwarz-weiße oder graue Maske auswählen; keine farbige Vorschau.')
            mask = Image.fromarray(np.rint(rgba[..., 0].astype(float) * rgba[..., 3] / 255).astype('uint8'))
        else:
            mask = opened.convert('L')
    return validate_mask(mask, size)


def mask_payload(mask):
    """Transfer actual mask bytes; browser rendering never becomes model input."""
    return dict(encoding='gray8', width=mask.width, height=mask.height,
                data=base64.b64encode(mask.convert('L').tobytes()).decode('ascii'))


def json_file(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def save_result(folder, original, baseline, mask, result, request, seconds, *, diagnostics=None):
    if diagnostics is not None:
        from .diagnostics import validate
        validate(diagnostics,request.get('diagnostics'),baseline,mask,result,request)
    folder.mkdir(parents=True)
    source, output = np.asarray(baseline).astype('int16'), np.asarray(result).astype('int16')
    delta = np.abs(output - source)
    changed = np.any(delta != 0, axis=2)
    outside = np.asarray(mask) == 0
    if np.any(changed & outside):
        raise ValueError('Ergebnis verletzt den Schutz außerhalb der Maske.')
    upload_delta = np.abs(output - np.asarray(original).astype('int16'))
    metrics = dict(changed_pixels=int(changed.sum()), total_pixels=int(changed.size),
        changed_percent=round(float(changed.mean()) * 100, 4),
        max_channel_delta=int(delta.max()), outside_mask_identical=True, seconds=round(seconds, 3),
        upload_changed_pixels=int(np.any(upload_delta != 0, axis=2).sum()))
    images = {'original.png':original, 'base.png':baseline, 'mask.png':mask, 'result.png':result,
        'difference.png':Image.fromarray(np.clip(upload_delta * 4, 0, 255).astype('uint8')),
        'step_difference.png':Image.fromarray(np.clip(delta * 4, 0, 255).astype('uint8')),
        'overlay.png':Image.composite(Image.new('RGB', baseline.size, '#e34c59'), baseline,
            mask.point(lambda value: round(value * .45)))}
    if diagnostics is not None:
        from .diagnostics import metrics as diagnostic_metrics
        images.update(diagnostics)
        metrics['diagnostics']=diagnostic_metrics(diagnostics,baseline,mask,result)
    for name, image in images.items():
        image.save(folder / name)
    preview = Image.new('RGB', (min(600, original.width) * 3, min(600, original.height)))
    for index, image in enumerate((original, result, images['difference.png'])):
        thumbnail = ImageOps.contain(image, (preview.width // 3, preview.height))
        preview.paste(thumbnail, (index * (preview.width // 3), 0))
    preview.save(folder / 'comparison.png')
    json_file(folder / 'request.json', request)
    json_file(folder / 'metrics.json', metrics)
    with ZipFile(folder / 'bundle.zip', 'w', ZIP_DEFLATED) as archive:
        for path in sorted(folder.iterdir()):
            if path.suffix != '.zip':archive.write(path, path.name)
    return metrics


class AppearanceService:
    def __init__(self, workspace, *, provider=None, remote=None):
        self.workspace = Path(workspace).resolve()
        self.provider = provider or MaskProvider()
        self.images, self.jobs = {}, {}
        self.lock = threading.RLock()
        self.remote = remote
        self.actions_remote = None
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='appearance')

    def connection(self):
        with self.lock:
            return dict(connected=self.remote is not None,
                url=self.remote.url if self.remote else '', model=dict(self.remote.metadata) if self.remote else {})

    def configure_remote(self, url=None, token=None, *, disconnect=False):
        from .remote_inpainting import RemoteInpainter
        with self.lock:
            if any(job['status']=='running' and job.get('action')=='inpaint' for job in self.jobs.values()):
                raise ValueError('Die laufende GPU-Bearbeitung zuerst abwarten.')
            # The token stays in this server process, never in artifacts or localStorage.
            candidate = None if disconnect else RemoteInpainter(url,token).connect()
            self.remote = candidate
            return self.connection()

    def upload(self, data, filename='image'):
        image = read_image(data)
        ident = uuid4().hex
        folder = self.workspace / ident
        folder.mkdir(parents=True)
        image.save(folder / 'original.png');image.save(folder / 'base.png')
        Image.new('L', image.size).save(folder / 'mask.png')
        with self.lock:
            self.images[ident] = dict(original=image, base=image.copy(), folder=folder,
                busy=False, revision=0, latest=None, mask_meta=None, mask_review=None,prepared_action=None)
        return dict(image_id=ident, size=list(image.size), filename=Path(filename).name, revision=0)

    def entry(self, ident):
        with self.lock:
            if ident not in self.images:raise ValueError('Bild nicht gefunden. Bitte neu hochladen.')
            return self.images[ident]

    def submit(self, payload,*,validated_action=None):
        if any(key.startswith('_') for key in payload):raise ValueError('Interne Auftragsfelder sind nicht erlaubt.')
        if validated_action is not None:
            from src.face_actions.contract import validate
            payload=dict(payload,_validated_action=validate(validated_action))
        ident = payload.get('image_id')
        entry = self.entry(ident)
        if payload.get('action') not in ('mask', 'color', 'adopt', 'reset', 'export_inpaint', 'import_inpaint', 'inpaint'):
            raise ValueError('Unbekannte Bearbeitung.')
        with self.lock:
            if entry['busy']:raise ValueError('Bitte den laufenden Auftrag abwarten.')
            entry['busy'] = True
            job_id = uuid4().hex
            self.jobs[job_id] = dict(id=job_id, status='running', started=time.monotonic(), phase='Vorbereitung', action=payload['action'])
        self.pool.submit(self._run, job_id, entry, dict(payload))
        return dict(id=job_id)

    def actions_connection(self):
        with self.lock:
            remote=self.actions_remote
            return dict(connected=remote is not None,url=remote.url if remote else '',
                model=remote.metadata if remote else {})

    def configure_actions(self,payload):
        from src.face_actions.remote import RemoteActions
        remote=None if payload.get('disconnect') is True else RemoteActions(payload.get('url'),payload.get('token')).connect()
        with self.lock:self.actions_remote=remote
        return self.actions_connection()

    def interpret_action(self,text):
        if not isinstance(text,str) or not text.strip() or len(text)>4000:raise ValueError('1 bis 4000 Zeichen angeben.')
        with self.lock:
            remote=self.actions_remote
            if remote is None:raise ValueError('Qwen verbinden oder unten ein JSON ohne LLM prüfen.')
            if any(j['status']=='running' and j.get('action')=='interpret_action' for j in self.jobs.values()):
                raise ValueError('Eine Textprüfung läuft bereits.')
            ident=uuid4().hex
            self.jobs[ident]=dict(id=ident,status='running',started=time.monotonic(),phase='Qwen interpretiert Text; kein Bild wird verändert',action='interpret_action')
        self.pool.submit(self._interpret_action,ident,remote,text);return dict(id=ident)

    def _interpret_action(self,ident,remote,text):
        from src.face_actions.plans import plan_for
        try:
            decision,details=remote.interpret(text);plan=plan_for(decision)
            with self.lock:self.jobs[ident].update(status='done',outcome=dict(decision=plan['decision'],plan=plan,details=details))
        except Exception as error:
            with self.lock:self.jobs[ident].update(status='error',error=str(error))

    @staticmethod
    def action_plan(value):
        from src.face_actions.contract import decode_semantic,validate
        from src.face_actions.plans import plan_for
        return plan_for(decode_semantic(value) if isinstance(value,str) else validate(value))

    def prepare_action(self,payload):
        plan=self.action_plan(payload.get('decision'))
        if not plan['executable']:raise ValueError('Rückfrage, Hilfe oder Nichtänderung: kein Bildauftrag.')
        if plan['tool']=='warp':raise ValueError('Warping-Auftrag in der bestehenden Warping-Anwendung oder per JSON-Import testen.')
        return self.submit(dict(image_id=payload.get('image_id'),revision=payload.get('revision'),
            action='mask',**plan['mask']),validated_action=plan['decision'])

    def apply_action(self,payload):
        plan=self.action_plan(payload.get('decision'))
        if not plan['executable'] or plan['tool']=='warp':raise ValueError('Kein ausführbarer Appearance-Auftrag.')
        entry=self.entry(payload.get('image_id'))
        with self.lock:
            prepared=entry.get('prepared_action') or {}
            if prepared.get('decision')!=plan['decision'] or prepared.get('revision')!=entry['revision']:
                raise ValueError('Zuerst die Maske genau für diesen JSON-Auftrag vorbereiten.')
        # Caller-supplied job fields and SDXL prompts are never used here.
        return self.submit(dict(plan['job'],image_id=payload.get('image_id'),revision=payload.get('revision'),
            mask=payload.get('mask'),review_token=payload.get('review_token')),validated_action=plan['decision'])

    def review_mask(self,payload):
        entry=self.entry(payload.get('image_id'))
        with self.lock:
            if entry['busy']:raise ValueError('Laufenden Auftrag zuerst abwarten.')
            if payload.get('confirmed') is not True:raise ValueError('Maske zuerst visuell prüfen und bestätigen.')
            if payload.get('revision')!=entry['revision']:raise ValueError('Arbeitsbild geändert. Maske erneut prüfen.')
            mask=read_mask(payload.get('mask'),entry['base'].size)
            reviewed=dict(token=secrets.token_urlsafe(24),image_sha256=digest(entry['base']),
                mask_sha256=digest(mask),revision=entry['revision'])
            entry['mask_review']=reviewed
            return dict(review_token=reviewed['token'],message='Diese Maske wurde ausdrücklich geprüft.')

    def require_mask_review(self,entry,mask,payload):
        if not (entry['mask_meta'] or {}).get('review_required'):return
        reviewed=entry.get('mask_review') or {}
        if (not reviewed or payload.get('review_token')!=reviewed.get('token') or
            reviewed.get('revision')!=entry['revision'] or reviewed.get('image_sha256')!=digest(entry['base']) or
            reviewed.get('mask_sha256')!=digest(mask)):
            raise ValueError('Automatischen Haar-/Bartvorschlag zuerst visuell prüfen und „Maske geprüft“ bestätigen. '
                'Nach Änderungen an Maske oder Arbeitsbild erneut bestätigen.')

    def state(self, ident):
        with self.lock:
            if ident not in self.jobs:raise ValueError('Auftrag nicht gefunden.')
            value = dict(self.jobs[ident])
        value['elapsed'] = round(time.monotonic() - value.pop('started'), 1)
        return value

    def _run(self, job_id, entry, payload):
        try:
            action = payload['action']
            if action in ('adopt', 'reset'):
                if action == 'adopt':
                    if entry['latest'] is None:raise ValueError('Zuerst eine Bearbeitung anwenden.')
                    with Image.open(entry['latest'] / 'result.png') as image:entry['base'] = image.convert('RGB')
                else:
                    entry['base'] = entry['original'].copy()
                    entry['latest'] = None
                entry['revision'] += 1
                entry['base'].save(entry['folder'] / 'base.png')
                Image.new('L', entry['base'].size).save(entry['folder'] / 'mask.png')
                entry['mask_meta'] = None
                entry['mask_review'] = None
                entry['prepared_action'] = None
                outcome = dict(status=action, revision=entry['revision'], message='Arbeitsbild aktualisiert. Maske bitte neu bestimmen.')
            else:
                if payload.get('revision') != entry['revision']:
                    raise ValueError('Das Arbeitsbild wurde geändert. Maske neu bestimmen.')
                region = payload.get('region')
                if region not in REGIONS:raise ValueError('Unbekannter Bereich.')
                if action == 'mask':
                    self.jobs[job_id]['phase'] = ('MediaPipe-Bearbeitungsfläche (ohne Bartdetektor)' if
                        region == 'beard' and payload.get('beard_mode') == 'create' else
                        'MediaPipe-Iris' if region == 'iris' else
                        'Bartsegmentierung (CPU; erster Aufruf lädt ggf. 92 MB Gewichte)' if region == 'beard' else
                        'Haut-/Haarsegmentierung (CPU)')
                    options = dict(side=payload.get('side', 'all'), pupil_fraction=payload.get('pupil_fraction', .32)) if region == 'iris' else {}
                    if region == 'beard':
                        options = dict(part=payload.get('beard_part', 'all'), confidence=payload.get('beard_confidence', .25),
                            mode=payload.get('beard_mode', 'detect'), scale=payload.get('beard_scale', 1.),
                            padding=payload.get('beard_padding', 0))
                        if payload.get('beard_style') is not None:options['style']=payload['beard_style']
                    mask, meta = self.provider.generate(entry['base'], region, **options)
                    validated=payload.get('_validated_action')
                    if validated is not None:meta=dict(meta,review_required=True)
                    validate_mask(mask, entry['base'].size).save(entry['folder'] / 'mask.png')
                    entry['mask_meta'] = dict(meta, region=region, revision=entry['revision'], mask_sha256=digest(mask))
                    entry['mask_review']=None
                    entry['prepared_action']=dict(decision=validated,revision=entry['revision']) if validated else None
                    outcome = dict(status='mask', mask=entry['mask_meta'], message='Maske erstellt. Bitte prüfen und bei Bedarf korrigieren.')
                elif action in ('export_inpaint','inpaint'):
                    from .packages import request_for, write_request
                    mask = read_mask(payload.get('mask'), entry['base'].size)
                    self.require_mask_review(entry,mask,payload)
                    request = request_for(entry['base'], mask, region, payload.get('operation'),
                        payload.get('prompt'), payload.get('parameters'), payload.get('negative_prompt', ''))
                    if action == 'export_inpaint':
                        run_id = uuid4().hex
                        write_request(entry['folder'] / 'runs' / run_id / 'request.zip', entry['base'], mask, request)
                        outcome = dict(status='exported', run_id=run_id, request=request,
                            message='Testpaket bereit. In Colab hochladen; dabei wird hier kein Bildmodell geladen.')
                    else:
                        with self.lock:remote = self.remote
                        if remote is None:raise ValueError('Zuerst den GPU-Dienst im Inpainting-Panel verbinden.')
                        source = write_request(entry['folder'] / 'requests' / job_id / 'request.zip',entry['base'],mask,request)
                        def progress(phase):
                            with self.lock:self.jobs[job_id]['phase'] = phase
                        content = remote.run(source,progress)
                        outcome = self._import_result(entry,content,job_id,expected=request,remote=remote,
                            review_token=payload.get('review_token'),validated_action=payload.get('_validated_action'))
                elif action == 'import_inpaint':
                    content = base64.b64decode(payload.get('content', ''), validate=True)
                    outcome = self._import_result(entry,content,job_id,review_token=payload.get('review_token'))
                else:
                    self.jobs[job_id]['phase'] = 'Farbe und Differenz berechnen'
                    mask = read_mask(payload.get('mask'), entry['base'].size)
                    self.require_mask_review(entry,mask,payload)
                    options = payload.get('parameters', {})
                    if not isinstance(options, dict):raise ValueError('Parameterobjekt erwartet.')
                    result = recolor(entry['base'], mask, **options)
                    run = entry['folder'] / 'runs' / uuid4().hex
                    request = dict(schema_version=1, backend='recolor-lab', region=region,
                        parameters=options, image_sha256=digest(entry['base']), mask_sha256=digest(mask),
                        mask_origin=entry['mask_meta'], mask_manually_changed=entry['mask_meta'] is None or
                            entry['mask_meta'].get('mask_sha256') != digest(mask), revision=entry['revision'])
                    if payload.get('_validated_action') is not None:request['validated_action']=payload['_validated_action']
                    metrics = save_result(run, entry['original'], entry['base'], mask, result, request,
                                          time.monotonic() - self.jobs[job_id]['started'])
                    entry['latest'] = run
                    outcome = dict(status='edited', run_id=run.name, metrics=metrics, request=request,
                        message=f"{metrics['changed_pixels']} Pixel verändert; außerhalb der Maske unverändert." if metrics['changed_pixels'] else
                            'Keine Pixel verändert. Farbanteil, Helligkeit und Zielfarbe prüfen; das Ergebnis entspricht dem Arbeitsbild.')
            with self.lock:self.jobs[job_id].update(status='done', outcome=outcome)
        except Exception as error:
            with self.lock:self.jobs[job_id].update(status='error', error=str(error), traceback=traceback.format_exc())
        finally:
            with self.lock:entry['busy'] = False

    def _import_result(self, entry, content, job_id, *, expected=None, remote=None,review_token=None,validated_action=None,set_latest=True):
        from .packages import zip_members, request_for
        from .diagnostics import FILES,read as read_diagnostics
        if len(content) > 20_000_000:raise ValueError('Ergebnis-ZIP maximal 20 MB.')
        data = zip_members(BytesIO(content), ('base.png','mask.png','result.png','request.json'),FILES)
        original = read_image(data['base.png']);result = read_image(data['result.png'])
        mask = read_mask(base64.b64encode(data['mask.png']).decode(),entry['base'].size)
        request = json.loads(data['request.json'])
        if not isinstance(request,dict):raise ValueError('Ungültiger Ergebnisauftrag.')
        self.require_mask_review(entry,mask,dict(review_token=review_token,operation=request.get('operation')))
        canonical = request_for(original,mask,request.get('region'),request.get('operation'),
            request.get('prompt'),request.get('parameters'),request.get('negative_prompt',''))
        if any(request.get(key)!=value for key,value in canonical.items()):
            raise ValueError('Ungültige Bildbindung oder Inpainting-Metadaten.')
        if expected is not None and any(request.get(key)!=value for key,value in expected.items()):
            raise ValueError('GPU-Ergebnis stimmt nicht mit dem gesendeten Auftrag überein.')
        if digest(original)!=digest(entry['base']) or result.size!=entry['base'].size:
            raise ValueError('Das Ergebnis gehört nicht zum aktuellen Arbeitsbild.')
        diagnostics=read_diagnostics(data,request,original,mask,result)
        if remote is not None:
            request = dict(request,transport='direct-gpu',remote_model=dict(remote.metadata),
                revision=entry['revision'],mask_origin=entry['mask_meta'],
                mask_manually_changed=entry['mask_meta'] is None or entry['mask_meta'].get('mask_sha256')!=digest(mask))
        if validated_action is not None:request=dict(request,validated_action=validated_action)
        run = entry['folder'] / 'runs' / uuid4().hex
        metrics = save_result(run,entry['original'],entry['base'],mask,result,request,
            time.monotonic()-self.jobs[job_id]['started'],diagnostics=diagnostics)
        if set_latest:entry['latest'] = run
        return dict(status='edited',run_id=run.name,metrics=metrics,request=request,
            diagnostics=metrics.get('diagnostics',dict(available=False)),
            message=f"Bild generiert: {metrics['changed_pixels']} Pixel verändert; außerhalb der Maske unverändert. Ob die gewünschte Änderung gelungen ist, bitte im Vergleich prüfen.")

    def artifact(self, ident, name, run_id=None):
        entry = self.entry(ident)
        if run_id is None:
            if name not in ('original.png', 'base.png', 'mask.png'):raise ValueError('Datei nicht verfügbar.')
            return entry['folder'] / name
        if not isinstance(run_id, str) or len(run_id) != 32 or any(c not in '0123456789abcdef' for c in run_id):
            raise ValueError('Ungültiger Ergebnisverweis.')
        if name not in ('original.png', 'base.png', 'mask.png', 'result.png', 'difference.png',
                        'step_difference.png', 'overlay.png', 'comparison.png', 'request.json', 'metrics.json', 'bundle.zip', 'request.zip',
                        'model_output.png','raw_candidate.png','inference_image.png','inference_mask.png'):
            raise ValueError('Datei nicht verfügbar.')
        return entry['folder'] / 'runs' / run_id / name

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
