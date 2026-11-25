"""UI-independent image session; the model stays loaded across independent edits."""
from datetime import datetime, timezone
from contextlib import contextmanager
from io import BytesIO
import json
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
from src.warping.common.editor import fingerprint
from .diagnostics import DiagnosticLog, error_details


class EditSession:
    def __init__(self, engine, workspace, *, detector_factory=None, prompt_version=None, bundle_sha256=None):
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
        self._recipes = None
        self._failures = {}
        self.progress = dict(phase='idle', started=None, phase_started=None)
        self.diagnostics = DiagnosticLog(self.workspace)
        self.last_error = None
        self.phase_callback = None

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
            self.filename = Path(filename).name
            self.last_edit = None
            self.last_response = None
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
            detection = detector.detect(self.original)
        self._phase('landmarks_map')
        annotations, failures = build_annotations(detection['pixel_xy'], self.original.size, FEATURES)
        folder = self.image_path.parent
        (folder/'landmarks.json').write_text(json.dumps(detection, ensure_ascii=False,
                                                       indent=2, allow_nan=False), encoding='utf-8')
        recipes = {}
        for feature, regions in annotations.items():
            path = folder/(feature+'.json')
            recipe = dict(schema_version=1, feature=feature, image_size=list(self.original.size),
                image_sha256=fingerprint(self.original),
                landmark_source=dict(provider='mediapipe', mapping_version=MAPPING_VERSION,
                                     model_sha256=detection['model']['sha256'],
                                     face_index=detection['face_index'], requires_visual_review=True))
            recipe['eyes' if feature == 'eyes' else 'regions'] = regions
            path.write_text(json.dumps(recipe, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
            recipes[feature] = path
        self._recipes, self._failures = recipes, failures

    def apply(self, text):
        with self._lock, self._processing() as started:
            if self.original is None:
                raise ValueError('Bitte zuerst ein Bild hochladen.')
            if not isinstance(text, str) or not text.strip() or len(text) > 4000:
                raise ValueError('Bitte einen Änderungswunsch mit 1 bis 4000 Zeichen eingeben.')
            landmark_seconds = 0.
            warp_seconds = 0.
            self.diagnostics.emit('request', text=text)
            decision, details = self.engine.interpret(text)
            interpreted = time.perf_counter()
            self.diagnostics.emit('model_response', decision=decision, details=details)
            self._phase('validate')
            if decision is None:
                raise ValueError(details.get('error', 'Keine vollständige Modellantwort. Bitte erneut versuchen.'))
            decision = validate_decision(decision)
            if decode_semantic(details.get('raw')) != decision:
                raise ValueError('Rohantwort und Modellentscheidung widersprechen sich; nichts geändert.')
            model = dict(self.engine.metadata, demo_prompt_version=self.prompt_version,
                         demo_bundle_sha256=self.bundle_sha256)
            if decision['status'] != 'edit':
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
                    outcome = execute(decision, self.image_path, [self._recipes[feature]],
                        output=self.workspace/'results', text=text, model=model)
                    warp_seconds = time.perf_counter()-warp_started
                    self._phase('save')
                    request = dict(schema_version=1, type='warping_request', text=text,
                        model=model, decision=decision, raw=details['raw'],
                        created_utc=datetime.now(timezone.utc).isoformat())
                    (Path(outcome['folder'])/'llm_request.json').write_text(
                        json.dumps(request, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
                    self.last_edit = outcome
            outcome['timings'] = dict(llm_seconds=round(interpreted-started, 3),
                image_seconds=round(time.perf_counter()-interpreted, 3),
                landmark_seconds=round(landmark_seconds, 3), warp_seconds=round(warp_seconds, 3),
                total_seconds=round(time.perf_counter()-started, 3))
            outcome['text'] = text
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
