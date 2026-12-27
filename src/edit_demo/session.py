"""UI-independent image session; the model stays loaded across independent edits."""
from datetime import datetime, timezone
from contextlib import contextmanager
from io import BytesIO
import json
import copy
from pathlib import Path
import threading
import time
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image, ImageOps

from src.landmarks.mapping import FEATURES, MAPPING_VERSION, build_annotations
from src.llm_edit.catalog import TITLES
from src.llm_edit.interpreter import validate_decision
from src.llm_edit.runner import execute
from src.llm_edit.semantic import decode_semantic
from src.llm_edit.dialogue import DialogueState, validate_for_request
from src.llm_edit.assistance import capabilities_text,help_decision
from src.warping.common.editor import fingerprint
from .diagnostics import DiagnosticLog, error_details


class EditSession:
    def __init__(self, engine, workspace, *, detector_factory=None, prompt_version=None, bundle_sha256=None,
                 dialogue=False, iterative=False):
        self.engine = engine
        self.workspace = Path(workspace).resolve()
        self.detector_factory = detector_factory
        self.prompt_version = prompt_version
        self.bundle_sha256 = bundle_sha256
        self._lock = threading.RLock()
        self.image_path = None
        self.original = None
        self.last_edit = None
        self.last_response = None
        self.last_interpretation = None
        self._recipes = None
        self._failures = {}
        self.progress = dict(phase='idle', started=None, phase_started=None)
        self.diagnostics = DiagnosticLog(self.workspace)
        self.last_error = None
        self.phase_callback = None
        self.dialogue = DialogueState() if dialogue else None
        self.iterative = iterative
        self.current = None
        self.current_path = None
        self.versions = []
        self.revision = 0

    @property
    def reference_image(self):
        return self.current if self.iterative else self.original

    @property
    def reference_path(self):
        return self.current_path if self.iterative else self.image_path

    def dialogue_status(self):
        return dict(revision=self.revision, can_undo=len(self.versions)>1,
                    reference='current' if self.iterative else 'original',
                    dialogue=None if self.dialogue is None else self.dialogue.snapshot())

    def control(self, action):
        with self._lock:
            if action=='cancel':
                if self.dialogue:self.dialogue.clear_pending()
                message='Offener Änderungswunsch abgebrochen. Das Bild bleibt unverändert.'
            elif action in ('undo','reset'):
                if not self.iterative or self.original is None:
                    raise ValueError('Für diese Sitzung ist kein iterativer Bildverlauf verfügbar.')
                if action=='undo':
                    if len(self.versions)<2:raise ValueError('Es gibt keine Änderung zum Rückgängigmachen.')
                    self.versions.pop()
                else:
                    self.versions=self.versions[:1]
                version=self.versions[-1]
                self.current_path=Path(version['path'])
                with Image.open(self.current_path) as image:self.current=image.convert('RGB').copy()
                self.last_edit=version['outcome']
                self.last_response=self.last_edit
                self._recipes=None
                self._failures={}
                self.revision+=1
                if self.dialogue:
                    self.dialogue.clear_pending()
                    self.dialogue.last_edit=copy.deepcopy(version['last_intent'])
                message='Letzte Änderung rückgängig gemacht.' if action=='undo' else 'Auf das hochgeladene Original zurückgesetzt.'
            else:
                raise ValueError('Unbekannte Dialogaktion.')
            if self.dialogue:
                self.dialogue.messages.append(dict(role='assistant',text=message))
                self.dialogue.messages=self.dialogue.messages[-100:]
            self.diagnostics.emit('dialogue_control',action=action,revision=self.revision)
            self._phase('done')
            return dict(status='control',action=action,message=message,**self.dialogue_status())

    def _phase(self, phase):
        now = time.perf_counter()
        self.progress = dict(phase=phase, started=self.progress['started'], phase_started=now)
        self.diagnostics.emit('phase', **self.progress)
        if self.phase_callback is not None:
            self.phase_callback(phase)

    def record_error(self, error, source):
        self.last_error = error_details(error, source)
        self.diagnostics.emit('error', **self.last_error)

    @contextmanager
    def _processing(self):
        started = time.perf_counter()
        self.progress = dict(phase='llm', started=started, phase_started=started)
        self.last_error = None
        self._phase('llm')
        try:
            yield started
        except Exception as error:
            self.record_error(error, 'processing')
            self._phase('error')
            raise
        except KeyboardInterrupt as error:
            self.record_error(error, 'processing')
            self._phase('interrupted')
            raise

    def set_image(self, content, filename='image'):
        with self._lock:
            with Image.open(BytesIO(bytes(content))) as opened:
                image = ImageOps.exif_transpose(opened).convert('RGB').copy()
            folder = self.workspace/'images'/uuid4().hex
            folder.mkdir(parents=True, exist_ok=False)
            path = folder/'original.png'
            image.save(path)
            self.image_path = path
            self.original = image
            self.current = image.copy()
            self.current_path = path
            self.revision = 0
            self.versions = [dict(path=str(path),outcome=None,last_intent=None)]
            if self.dialogue:self.dialogue=DialogueState()
            self.filename = Path(filename).name
            self.last_edit = None
            self.last_response = None
            self.last_interpretation = None
            self._recipes = None
            self._failures = {}
            self.progress = dict(phase='idle', started=None, phase_started=None)
            self.last_error = None
            self.diagnostics.emit('image_loaded', size=list(image.size))
            return image.copy()

    def _detect(self):
        self._phase('landmarks_start')
        if self.detector_factory is None:
            from src.landmarks.detector import FaceLandmarkDetector
            factory = FaceLandmarkDetector
        else:
            factory = self.detector_factory
        with factory() as detector:
            self._phase('landmarks_detect')
            detection = detector.detect(self.reference_image)
        self._phase('landmarks_map')
        annotations, failures = build_annotations(detection['pixel_xy'], self.reference_image.size, FEATURES)
        folder = (self.workspace/'annotations'/fingerprint(self.reference_image)) if self.iterative else self.image_path.parent
        folder.mkdir(parents=True,exist_ok=True)
        (folder/'landmarks.json').write_text(json.dumps(detection, ensure_ascii=False,
                                                       indent=2, allow_nan=False), encoding='utf-8')
        recipes = {}
        for feature, regions in annotations.items():
            path = folder/(feature+'.json')
            recipe = dict(schema_version=1, feature=feature, image_size=list(self.reference_image.size),
                image_sha256=fingerprint(self.reference_image),
                landmark_source=dict(provider='mediapipe', mapping_version=MAPPING_VERSION,
                                     model_sha256=detection['model']['sha256'],
                                     face_index=detection['face_index'], requires_visual_review=True))
            recipe['eyes' if feature == 'eyes' else 'regions'] = regions
            path.write_text(json.dumps(recipe, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
            recipes[feature] = path
        self._recipes, self._failures = recipes, failures

    def apply(self, text):
        if self.dialogue and isinstance(text,str) and text.strip() in ('/cancel','/undo','/reset'):
            return self.control(text.strip()[1:])
        with self._lock, self._processing() as started:
            help_shortcut=self.dialogue is not None and isinstance(text,str) and text.strip() in ('/help','/hilfe')
            if self.original is None and not help_shortcut:
                raise ValueError('Bitte zuerst ein Bild hochladen.')
            if not isinstance(text, str) or not text.strip() or len(text) > 4000:
                raise ValueError('Bitte einen Änderungswunsch mit 1 bis 4000 Zeichen eingeben.')
            landmark_seconds = 0.
            warp_seconds = 0.
            self.diagnostics.emit('request', text=text)
            self.last_interpretation=None
            pending_before=copy.deepcopy(self.dialogue.pending) if self.dialogue else None
            model_request = self.dialogue.request(text) if self.dialogue else text
            repeated=self.dialogue.repeat(text) if self.dialogue else None
            decision, details = help_decision() if help_shortcut else repeated if repeated else self.engine.interpret(model_request)
            details=dict(details,source='capability_help' if help_shortcut else 'dialogue_repeat' if repeated else 'llm')
            self.last_interpretation=dict(source=details['source'],decision=decision,details=details)
            interpreted = time.perf_counter()
            self.diagnostics.emit('model_response', decision=decision, details=details)
            self._phase('validate')
            if decision is None:
                raise ValueError(details.get('error', 'Keine vollständige Modellantwort. Bitte erneut versuchen.'))
            if not self.dialogue:decision = validate_decision(decision)
            decoded = validate_for_request(model_request,details.get('raw')) if self.dialogue else decode_semantic(details.get('raw'))
            if decoded != decision:
                raise ValueError('Rohantwort und Modellentscheidung widersprechen sich; nichts geändert.')
            model = dict(self.engine.metadata, demo_prompt_version=self.prompt_version,
                         demo_bundle_sha256=self.bundle_sha256, resolution_source=details['source'])
            if decision['status']=='help':
                self.dialogue.pending=pending_before
                outcome=dict(status='help',decision=decision,message=capabilities_text(text,
                    available=tuple(self._recipes) if self._recipes is not None else FEATURES,
                    detected=self._recipes is not None))
            elif decision['status'] != 'edit':
                outcome = execute(decision, None, [], text=text, model=model)
            else:
                feature = decision['instruction']['region']
                if feature not in FEATURES:
                    outcome = dict(status='unavailable', decision=decision,
                        message=f'{TITLES[feature]} wird in dieser automatischen Demo noch nicht unterstützt. '
                                'Bitte Nase, Augen, Augenbrauen, Lippen oder Mund wählen.')
                else:
                    if self._recipes is None:
                        landmark_started = time.perf_counter()
                        self._detect()
                        landmark_seconds = time.perf_counter()-landmark_started
                    if feature not in self._recipes:
                        reasons = '; '.join(self._failures.get(feature, {}).values())
                        raise ValueError(f'Für {TITLES[feature]} wurden keine gültigen Landmarken erkannt. '
                                         +(reasons or 'Bitte ein anderes Bild verwenden.'))
                    self._phase('warp')
                    warp_started = time.perf_counter()
                    reference_path=self.reference_path
                    reference_sha256=fingerprint(self.reference_image)
                    outcome = execute(decision, reference_path, [self._recipes[feature]],
                        output=self.workspace/'results', text=text, model=model)
                    warp_seconds = time.perf_counter()-warp_started
                    self._phase('save')
                    request = dict(schema_version=1, type='warping_request', text=text,
                        model=model, decision=decision, raw=details['raw'],
                        model_request=model_request, resolution_source=details['source'], reference_sha256=reference_sha256,
                        reference_image=str(reference_path),
                        created_utc=datetime.now(timezone.utc).isoformat())
                    (Path(outcome['folder'])/'llm_request.json').write_text(
                        json.dumps(request, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
                    if self.iterative:
                        with Image.open(outcome['result']) as opened:
                            next_image=opened.convert('RGB').copy()
                        self.original.save(Path(outcome['folder'])/'uploaded_original.png')
                        self.current=next_image
                        self.current_path=Path(outcome['result'])
                        self._recipes=None
                        self._failures={}
                        self.revision+=1
                    self.last_edit = outcome
            if self.dialogue:
                response=self.dialogue.observe(text,decision,details['raw'],applied=outcome['status']=='edited',message=outcome['message'])
                if response:outcome['message']=response
                outcome.update(self.dialogue_status())
                if outcome['status']=='edited':
                    (Path(outcome['folder'])/'dialogue.json').write_text(
                        json.dumps(self.dialogue.snapshot(),ensure_ascii=False,indent=2),encoding='utf-8')
            if self.iterative and outcome['status']=='edited':
                self.versions.append(dict(path=str(self.current_path),outcome=outcome,
                    last_intent=copy.deepcopy(self.dialogue.last_edit) if self.dialogue else None))
                if self.dialogue:outcome.update(self.dialogue_status())
            outcome['timings'] = dict(llm_seconds=round(interpreted-started, 3),
                image_seconds=round(time.perf_counter()-interpreted, 3),
                landmark_seconds=round(landmark_seconds, 3), warp_seconds=round(warp_seconds, 3),
                total_seconds=round(time.perf_counter()-started, 3))
            outcome['text'] = text
            outcome['interpretation']=dict(source=details['source'],decision=decision,details=details)
            self.last_response = outcome
            self.diagnostics.emit('response', outcome=outcome)
            self._phase('done')
            return outcome

    def result_archive(self):
        with self._lock:
            if self.last_edit is None:
                raise ValueError('Es gibt noch kein bearbeitetes Bild zum Herunterladen.')
            folder = Path(self.last_edit['folder'])
            path = folder.parent/(folder.name+'.zip')
            with ZipFile(path, 'w', ZIP_DEFLATED) as archive:
                for file in sorted(folder.iterdir()):
                    if file.is_file():
                        archive.write(file, file.name)
            return path
