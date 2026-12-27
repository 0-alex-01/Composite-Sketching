"""Local image/session state, jobs and explicit manual parameter execution."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
import json
import math
import threading
import time
import traceback
from uuid import uuid4
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from PIL import Image, ImageChops

from src.edit_demo.session import EditSession
from src.llm_edit.catalog import CATALOG, FEATURES, TITLES, spec_for
from src.llm_edit.dialogue import PROMPT_VERSION
from src.landmarks.mapping import FEATURES as AUTO_FEATURES
from src.llm_edit.runner import load_annotations
from src.warping.common.artifacts import run_path
from src.warping.common.editor import save_run
from src.warping.common.deformation import warp_regions
from src.warping.eyes.deformation import warp_eyes
from src.warping.eyes.editor import save_run as save_eye_run
from src.warping.eyes.parameters import EyeParameters
from .remote import DisconnectedInterpreter


@contextmanager
def browser_landmarks():
    # Keep Torch/FACER in the main environment. The existing bridge runs
    # MediaPipe in src/landmarks/.venv when it is unavailable in this process.
    from types import SimpleNamespace
    from src.appearance.masks import detect_landmarks
    yield SimpleNamespace(detect=detect_landmarks)


def parameter_type(feature):
    return EyeParameters if feature == 'eyes' else spec_for(feature).parameter_type


class RecordedInterpreter:
    """Capture the latest reply, including clarification, per independent job."""
    def __init__(self, delegate):
        self.delegate, self.metadata = delegate, delegate.metadata
        self.decision, self.details = None, None

    def interpret(self, text):
        self.decision, self.details = self.delegate.interpret(text)
        return self.decision, self.details


def extent_for(feature, annotation):
    points = np.asarray(annotation['contour' if feature == 'eyes' else 'points'], dtype=float)
    return float(np.linalg.norm(points[4]-points[0]) if feature == 'eyes' else np.ptp(points, axis=0).max())


def controls_for(feature, annotation):
    extent = extent_for(feature, annotation)
    items = []
    for (region, _), op in CATALOG.items():
        if region != feature:
            continue
        scale = extent if op.unit == 'px' else annotation['iris_radius'] if op.unit == 'iris' else 1
        items.append(dict(name=op.name, label=op.label, neutral=op.neutral,
            low=op.low*scale, high=op.high*scale,
            unit='px' if op.unit in ('px','iris') else '°' if op.name == 'tilt_deg' else 'Faktor/Anteil'))
    return items


def inspect_result(outcome, original):
    folder = Path(outcome['folder'])
    def read(name):
        path = folder/name
        return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else None
    metrics, instruction, recipe = read('run.json'), read('instruction.json'), read('edit.json')
    with Image.open(folder/'result.png') as opened:
        result = opened.convert('RGB')
        delta = np.abs(np.asarray(original).astype(np.int16)-np.asarray(result).astype(np.int16))
        changed = np.any(delta != 0, axis=2)
        bbox = ImageChops.difference(original, result).getbbox()
        Image.fromarray(np.clip(delta*4,0,255).astype(np.uint8)).save(folder/'difference.png')
        with Image.open(folder/'original.png') as step_input:
            step=step_input.convert('RGB')
            step_delta=np.abs(np.asarray(step).astype(np.int16)-np.asarray(result).astype(np.int16))
            step_changed=np.any(step_delta!=0,axis=2)
            step_bbox=ImageChops.difference(step,result).getbbox()
            Image.fromarray(np.clip(step_delta*4,0,255).astype(np.uint8)).save(folder/'step_difference.png')
    mapping = None
    if outcome.get('decision') and outcome['decision'].get('instruction'):
        intent = outcome['decision']['instruction']
        operation = CATALOG[(intent['region'],intent['operation'])]
        mapping = dict(operation=intent, neutral=operation.neutral, unit=operation.unit,
            levels={level:operation.value(intent['direction'],level) for level in ('small','medium','strong')},
            selected=operation.value(intent['direction'],intent['intensity']),
            conversion='Multiplikation mit Merkmalsausdehnung' if operation.unit=='px' else
                       'Multiplikation mit Irisradius' if operation.unit=='iris' else 'Direkter Zahlenwert')
    return dict(instruction=instruction, recipe=recipe, metrics=metrics, llm=read('llm_request.json'), mapping=mapping,
        difference=dict(changed_pixels=int(changed.sum()), total_pixels=int(changed.size),
            percent=round(float(changed.mean())*100,4), bbox=bbox, gain=4),
        step_difference=dict(changed_pixels=int(step_changed.sum()),total_pixels=int(step_changed.size),
            percent=round(float(step_changed.mean())*100,4),bbox=step_bbox,gain=4),
        resolved_parameters=(instruction or {}).get('resolved_parameters') or (recipe or {}).get('edits'))


class Workbench:
    def __init__(self, workspace, *, detector_factory=None):
        self.workspace = Path(workspace).resolve()
        self.detector_factory = detector_factory or browser_landmarks
        self.engine = DisconnectedInterpreter()
        self.sessions, self.jobs, self.results = {}, {}, {}
        self.lock = threading.RLock()
        self.pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix='face-edit')

    def upload(self, content, filename):
        ident = uuid4().hex
        session = EditSession(self.engine, self.workspace/ident, detector_factory=self.detector_factory,
                              prompt_version=PROMPT_VERSION,dialogue=True,iterative=True)
        session.set_image(content, filename)
        manual=EditSession(DisconnectedInterpreter(),self.workspace/ident/'manual',detector_factory=self.detector_factory)
        manual.set_image(content,filename)
        with self.lock:
            self.sessions[ident] = dict(session=session,manual=manual,busy=False)
        return dict(image_id=ident, size=list(session.original.size), filename=session.filename)

    def get(self, ident):
        if ident not in self.sessions:
            raise ValueError('Bild nicht mehr verfügbar. Bitte erneut hochladen.')
        return self.sessions[ident]

    def submit(self, ident, kind, payload):
        with self.lock:
            entry = self.get(ident)
            if entry['busy']:
                raise ValueError('Für dieses Bild läuft bereits eine Bearbeitung.')
            entry['busy'] = True
            job_id = uuid4().hex
            job = dict(id=job_id, image_id=ident, status='queued', kind=kind, created=time.time())
            self.jobs[job_id] = job
            engine = self.engine  # Freeze the connection for this request.
            self.pool.submit(self._run, entry, job, kind, payload, engine)
            return dict(job)

    def _run(self, entry, job, kind, payload, engine):
        session = entry['manual'] if kind in ('manual','manual_reference') else entry['session']
        try:
            job['status'] = 'running'
            if kind == 'text':
                session.engine = RecordedInterpreter(engine)
                outcome = session.apply(payload.get('text'))
            elif kind == 'manual':
                outcome = self.manual(session, payload)
            elif kind == 'prepare':
                with session._lock:
                    if session._recipes is None:
                        session._detect()
                    session._phase('done')
                    entry['manual']._recipes=dict(session._recipes)
                    entry['manual']._failures=dict(session._failures)
                outcome = dict(status='prepared', message='Gesichtsmerkmale vorbereitet.')
            elif kind in ('undo','reset','cancel'):
                outcome=session.control(kind)
            elif kind=='manual_reference':
                source=payload.get('source_result')
                if source:
                    selected=self.results.get(source)
                    if selected is None or selected['image_id']!=job['image_id']:
                        raise ValueError('Der Schritt gehört nicht zu diesem Bild.')
                    image=selected['folder']/'original.png'
                else:
                    image=entry['session'].image_path
                session.set_image(image.read_bytes(),image.name)
                if source:
                    recipe_path=selected['folder']/'edit.json'
                    annotations=load_annotations(session.original,[recipe_path])
                    feature=next(iter(annotations))
                    if feature in AUTO_FEATURES:session._detect()
                    if session._recipes is None:session._recipes={}
                    session._recipes[feature]=recipe_path
                else:
                    session._detect()
                outcome=dict(status='prepared',message='Eingabebild des ausgewählten Schritts als manuelle Referenz übernommen.' if source else
                    'Upload-Original als manuelle Referenz wiederhergestellt.')
            else:
                raise ValueError('Unbekannter Auftrag.')
            response = dict(outcome)
            if kind == 'text' and 'interpretation' not in response and session.engine.decision is not None:
                response['interpretation'] = dict(decision=session.engine.decision, details=session.engine.details)
            if outcome['status'] == 'edited':
                result_id = uuid4().hex
                details = inspect_result(outcome, session.original)
                with self.lock:
                    self.results[result_id] = dict(folder=Path(outcome['folder']), image_id=job['image_id'],response=response)
                response.update(result_id=result_id, details=details)
            if outcome['status']=='control':
                response['restored']=next((item['response'] for item in self.results.values()
                    if session.last_edit and item['folder']==Path(session.last_edit['folder'])),None)
            if kind not in ('manual','manual_reference'):
                response.update(entry['session'].dialogue_status())
            job.update(status='done', outcome=response)
        except Exception as error:
            session.record_error(error, 'browser_'+kind)
            session._phase('error')
            job.update(status='error', error=str(error), traceback=traceback.format_exc())
            if kind=='text':
                job.update(dialogue_status=session.dialogue_status(),interpretation=session.last_interpretation)
        finally:
            with self.lock:
                entry['busy'] = False

    def state(self, job_id):
        with self.lock:
            if job_id not in self.jobs:
                raise ValueError('Auftrag nicht gefunden.')
            job = dict(self.jobs[job_id])
            entry=self.get(job['image_id'])
            session=entry['manual'] if job['kind'] in ('manual','manual_reference') else entry['session']
            job['progress'] = dict(session.progress)
            job['elapsed'] = round(time.time()-job['created'],1)
            return job

    def catalog(self, ident):
        session = self.get(ident)['manual']
        recipes = session._recipes or {}
        features = []
        for feature in FEATURES:
            item = dict(name=feature, title=TITLES[feature], available=feature in recipes,
                        paired=feature=='eyes' or spec_for(feature).paired, sides={})
            if feature in recipes:
                recipe = json.loads(Path(recipes[feature]).read_text(encoding='utf-8'))
                regions = recipe.get('eyes',recipe.get('regions'))
                item['sides'] = {name:controls_for(feature, annotation) for name,annotation in regions.items()}
            features.append(item)
        return dict(features=features, failures=session._failures)

    def import_recipe(self, ident, recipe):
        with self.lock:
            entry = self.get(ident)
            if entry['busy']:
                raise ValueError('Bitte die laufende Bearbeitung abwarten.')
            session = entry['manual']
            path = session.image_path.parent/('import_'+uuid4().hex+'.json')
            path.write_text(json.dumps(recipe, allow_nan=False), encoding='utf-8')
            try:
                available = load_annotations(session.original, [path])
            except Exception:
                path.unlink(missing_ok=True)
                raise
            if session._recipes is None:
                session._recipes = {}
            feature = next(iter(available))
            session._recipes[feature] = path
            return dict(feature=feature, message='Bildgebundene Annotation übernommen.')

    def manual(self, session, payload):
        with session._lock:
            feature = payload.get('feature')
            if feature not in FEATURES:
                raise ValueError('Unbekannter Bereich.')
            if session._recipes is None:
                session._detect()
            if feature not in session._recipes:
                raise ValueError('Für diesen Bereich bitte eine bildgebundene edit.json importieren.')
            regions = load_annotations(session.original,[session._recipes[feature]])[feature]
            values = payload.get('parameters')
            if not isinstance(values,dict) or not values or not set(values)<=set(regions):
                raise ValueError('Ungültige Bildseiten oder fehlende Parameter.')
            edits = {}
            for name, params in values.items():
                if not isinstance(params,dict):
                    raise ValueError('Reglerwerte müssen ein Objekt bilden.')
                limits = {c['name']:c for c in controls_for(feature,regions[name])}
                for key,value in params.items():
                    if key == 'iris_mode' and feature == 'eyes' and value in ('fixed','follow','free'):
                        continue
                    control = limits.get(key)
                    if (control is None or isinstance(value,bool) or not isinstance(value,(int,float))
                            or not math.isfinite(value) or not control['low']-1e-9<=value<=control['high']+1e-9):
                        raise ValueError(f'Ungültiger Reglerwert: {key}.')
                edits[name] = parameter_type(feature)(**params)
            session._phase('warp')
            start = time.perf_counter()
            result, mask, metrics = (warp_eyes(session.original,regions,edits) if feature=='eyes' else
                                    warp_regions(session.original,regions,edits,spec_for(feature)))
            folder = run_path(session.workspace/'results', 'manual-'+feature, session.image_path)
            if feature == 'eyes':
                save_eye_run(folder,session.original,session.image_path,regions,edits,result,mask,metrics,{})
            else:
                save_run(folder,session.image_path,session.original,regions,edits,result,mask,metrics,spec_for(feature),{})
            record = dict(schema_version=1, mode='manual', feature=feature,
                resolved_parameters={name:p.to_dict() for name,p in edits.items()},
                source_result=payload.get('source_result'), reference='uploaded_original')
            (folder/'instruction.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
            outcome = dict(status='edited', message='Manuelle Regler angewendet.' if metrics['changed_pixels'] else
                'Neutralstellung: Ergebnis entspricht dem Original.', folder=str(folder),result=str(folder/'result.png'),
                decision=None,timings=dict(total_seconds=round(time.perf_counter()-start,3)))
            session.last_edit = session.last_response = outcome
            session.diagnostics.emit('manual_response', outcome=outcome, parameters=record)
            session._phase('done')
            return outcome

    def artifact(self, result_id, name):
        if name not in ('result.png','original.png','uploaded_original.png','difference.png','step_difference.png','comparison.png','instruction.json','run.json','edit.json','llm_request.json','dialogue.json'):
            raise ValueError('Unbekannte Ergebnisdatei.')
        return self.results[result_id]['folder']/name

    def archive(self, result_id):
        folder = self.results[result_id]['folder']
        path = folder.parent/'result_bundle.zip'
        with self.lock:
            if not path.is_file():
                partial = path.with_suffix('.zip.tmp')
                with ZipFile(partial,'w',ZIP_DEFLATED) as archive:
                    for file in sorted(folder.iterdir()):
                        if file.is_file():
                            archive.write(file,file.name)
                partial.replace(path)
        return path

    def close(self):
        self.pool.shutdown(wait=True)
        if hasattr(self,'lab'):self.lab.close()
