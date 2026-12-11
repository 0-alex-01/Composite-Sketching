"""One image history, independent of notebook UI and language/model backends."""
from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path
from uuid import uuid4

import numpy as np
from PIL import Image

from src.appearance.colors import recolor
from src.appearance.masks import MaskProvider, detect_landmarks, validate_mask
from src.appearance.service import digest, read_image
from src.face_actions.plans import plan_for


class ExistingTools:
    """Lazy adapters; no model is initialized by constructing a session."""

    def __init__(self, *, masks=None, detect=None, inpainter=None):
        self.masks = masks if masks is not None else MaskProvider()
        self.detect = detect if detect is not None else detect_landmarks
        self.inpainter = inpainter

    def mask(self, image, plan):
        options = dict(plan['mask'])
        region = options.pop('region')
        rename = {'beard_mode': 'mode', 'beard_part': 'part', 'beard_style': 'style'}
        options = {rename.get(key, key): value for key, value in options.items()}
        return self.masks.generate(image, region, **options)[0]

    def prepare_ears(self, image, plan, folder):
        from PIL import ImageDraw
        from src.warping.ears.detection import ear_regions
        from src.warping.common.editor import fingerprint
        points = np.asarray(self.detect(image)['pixel_xy'])
        segmenter = self.masks.get_segmenter()
        labels = segmenter.segment(image, require_single=True, face_landmarks=points)
        regions, metadata = ear_regions(labels, segmenter.parser.label_names, image.size, float(points[1, 0]))
        side = plan['decision']['action']['selection']
        if side == 'all' and len(regions) != 2:
            raise ValueError('Nur ein Ohr erkannt. Bitte die sichtbare Bildseite einzeln auswählen.')
        if side != 'all' and side not in regions:
            raise ValueError('Auf dieser Bildseite wurde kein sichtbares Ohr erkannt.')
        # Protect central facial features while allowing the ear attachment to move.
        polygons = [points[ids].tolist() for ids in (
            [33,160,158,133,153,144], [263,387,385,362,380,373],
            [168,98,2,327], [61,40,0,270,291,321,17,91])]
        preview = image.copy()
        draw = ImageDraw.Draw(preview)
        for name, region in regions.items():
            region['protected_polygons'] = polygons
            if side == 'all' or side == name:
                outline = [tuple(p) for p in region['points']]
                draw.line(outline + outline[:1], fill='#b7a3ff', width=3)
                for x, y in outline:
                    draw.ellipse((x-3, y-3, x+3, y+3), fill='#7755dd')
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / 'ears.json'
        path.write_text(json.dumps(dict(schema_version=1, feature='ears',
            image_size=list(image.size), image_sha256=fingerprint(image), regions=regions,
            metadata=metadata)), encoding='utf-8')
        return (path,), preview

    def warp(self, image, plan, folder, recipes=()):
        from src.landmarks.mapping import build_annotations
        from src.llm_edit.runner import execute
        from src.warping.common.editor import fingerprint
        feature = plan['decision']['action']['region']
        source = folder / 'input.png'
        image.save(source)
        paths = list(recipes)
        if not paths:
            detection = self.detect(image)
            annotations, failures = build_annotations(detection['pixel_xy'], image.size, (feature,))
            if feature not in annotations:
                raise ValueError(f'Keine gültigen Landmarken für {feature}: {failures}')
            recipe = dict(schema_version=1, feature=feature, image_size=list(image.size),
                          image_sha256=fingerprint(image))
            recipe['eyes' if feature == 'eyes' else 'regions'] = annotations[feature]
            path = folder / 'annotation.json'
            path.write_text(json.dumps(recipe), encoding='utf-8')
            paths = [path]
        outcome = execute(plan['warping_decision'], source, paths, output=folder / 'warp')
        with Image.open(outcome['result']) as opened:
            return opened.convert('RGB').copy(), outcome

    def inpaint(self, image, mask, plan, folder, progress):
        from src.appearance.packages import request_for, write_request, zip_members
        from src.appearance.diagnostics import FILES, read as read_diagnostics
        from src.appearance.remote_inpainting import RemoteInpainter
        job = plan['job']
        request = request_for(image, mask, job['region'], job['operation'], job['prompt'],
                              job['parameters'], job['negative_prompt'])
        source = write_request(folder / 'request.zip', image, mask, request)
        if self.inpainter is None:
            raise ValueError('SDXL ist nicht verbunden. Im Bereich Verbindungen konfigurieren.')
        if isinstance(self.inpainter, RemoteInpainter):
            content = self.inpainter.run(source, progress)
        else:
            outcome = self.inpainter.run(source, folder / 'inpaint', progress=progress)
            content = (Path(outcome['folder']) / 'bundle.zip').read_bytes()
        data = zip_members(BytesIO(content), ('base.png', 'mask.png', 'result.png', 'request.json'), FILES)
        returned = json.loads(data['request.json'])
        if any(returned.get(key) != value for key, value in request.items()):
            raise ValueError('Inpainting-Antwort gehört nicht zum gesendeten Auftrag.')
        with Image.open(BytesIO(data['mask.png'])) as opened:
            returned_mask = opened.copy()
        result = read_image(data['result.png'])
        if digest(read_image(data['base.png'])) != digest(image) or digest(returned_mask) != digest(mask):
            raise ValueError('Inpainting-Bild oder Maske stimmen nicht überein.')
        read_diagnostics(data, returned, image, mask, result)
        (folder / 'inpainting-result.zip').write_bytes(content)
        return result, dict(request=returned, message='Inpainting ausgeführt; Bildqualität bitte prüfen.')


class IntegratedSession:
    def __init__(self, workspace='.cache/integrated_prototype', *, engine=None, tools=None):
        self.workspace = Path(workspace) / uuid4().hex
        self.engine = engine
        self.tools = tools if tools is not None else ExistingTools()
        self.history = []
        self.cursor = 0
        self.revision = 0
        self.dialogue = []
        self.pending = None
        self.question = None
        self.last_details = {}

    @property
    def current(self):
        if not self.history:
            raise ValueError('Zuerst ein Bild laden.')
        return self.history[self.cursor]['image'].copy()

    @property
    def original(self):
        return self.history[0]['image'].copy() if self.history else None

    @property
    def transformations(self):
        return [deepcopy(item['decision']) for item in self.history[1:self.cursor + 1]]

    def load(self, content):
        image = read_image(content)
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.history = [dict(image=image, decision=None, details={})]
        self.cursor = 0
        self.revision += 1
        self.pending = self.question = None
        self.dialogue = []
        self.last_details = {}

    def interpret(self, text):
        if not isinstance(text, str) or not text.strip():
            raise ValueError('Bitte einen Änderungswunsch eingeben.')
        if self.engine is None:
            raise ValueError('Qwen ist nicht verbunden. Verbindungen öffnen.')
        self.pending = None
        self.dialogue.append(dict(role='user', content=text))
        request = text if self.question is None else (
            f'Ursprünglicher Wunsch: {self.question[0]}\n'
            f'Rückfrage: {self.question[1]}\nAntwort: {text}')
        decision, details = self.engine.interpret(request)
        plan = plan_for(decision)
        self.last_details = deepcopy(details)
        if plan['executable']:
            self.question = None
            return self.prepare(decision)
        question = decision.get('question')
        self.question = (request, question) if decision['status'] == 'clarify' else None
        message = question or ('Keine Bildänderung angefordert.' if decision['status'] == 'noop'
                              else 'Möglich sind geometrische Änderungen, Farben und Bartänderungen. Bitte eine Änderung pro Schritt nennen.')
        self.dialogue.append(dict(role='assistant', content=message))
        return plan

    def prepare(self, decision, *, mask=None, recipes=()):
        self.pending = None
        plan = plan_for(decision)
        if not plan['executable']:
            raise ValueError('Dieser Auftrag enthält keine ausführbare Änderung.')
        image = self.current
        preview = None
        if plan['tool'] == 'warp' and plan['decision']['action']['region'] == 'ears' and not recipes:
            recipes, preview = self.tools.prepare_ears(image, plan, self.workspace / 'proposals' / uuid4().hex)
        if plan['tool'] != 'warp':
            mask = self.tools.mask(image, plan) if mask is None else mask
            mask = validate_mask(mask, image.size).copy()
        self.pending = dict(plan=deepcopy(plan), revision=self.revision, image_sha256=digest(image),
                            mask=mask, recipes=tuple(recipes), geometry_preview=preview)
        return plan

    def prepare_inpainting(self, *, region, operation, prompt, mask, parameters=None,
                           negative_prompt='different person, distorted face, artifacts'):
        """Existing manual presets share the same state, without extending Qwen's contract."""
        from src.appearance.packages import request_for
        self.pending = None
        image = self.current
        mask = validate_mask(mask, image.size).copy()
        request = request_for(image, mask, region, operation, prompt, parameters, negative_prompt)
        decision = dict(source='manual-inpainting', action=dict(tool='inpaint', region=region,
                        operation=operation, reference='current'))
        plan = dict(executable=True, tool='inpaint', decision=decision,
                    job=dict(action='inpaint', **{key: request[key] for key in (
                        'region', 'operation', 'prompt', 'parameters', 'negative_prompt')}))
        self.pending = dict(plan=plan, revision=self.revision, image_sha256=digest(image),
                            mask=mask, recipes=())
        return deepcopy(plan)

    def apply(self, *, reviewed=False, progress=lambda message: None):
        pending = self.pending
        if pending is None:
            raise ValueError('Zuerst einen Auftrag vorbereiten.')
        image = self.current
        if pending['revision'] != self.revision or pending['image_sha256'] != digest(image):
            raise ValueError('Bildrevision hat sich geändert. Auftrag erneut vorbereiten.')
        plan, mask = pending['plan'], pending['mask']
        if (mask is not None or pending.get('geometry_preview') is not None) and not reviewed:
            raise ValueError('Zuerst die angezeigte Maske prüfen und bestätigen.')
        folder = self.workspace / 'runs' / uuid4().hex
        folder.mkdir(parents=True)
        progress('Bildänderung wird ausgeführt …')
        if plan['tool'] == 'warp':
            result, details = self.tools.warp(image, plan, folder, pending['recipes'])
        elif plan['tool'] == 'color':
            result = recolor(image, mask, **plan['job']['parameters'])
            details = dict(message='Farbänderung angewendet.', parameters=plan['job']['parameters'])
        else:
            result, details = self.tools.inpaint(image, mask, plan, folder, progress)
        if not isinstance(result, Image.Image) or result.mode != 'RGB' or result.size != image.size:
            raise ValueError('Das Werkzeug lieferte ein ungültiges Bild.')
        changed = np.any(np.asarray(image) != np.asarray(result), axis=2)
        if mask is not None and np.any(changed & (np.asarray(mask) == 0)):
            raise ValueError('Das Werkzeug hat Pixel außerhalb der Maske verändert.')
        if not changed.any():
            raise ValueError('Keine Pixeländerung; es wird kein erfolgreicher Schritt gespeichert.')
        record = dict(decision=plan['decision'], details=details, changed_pixels=int(changed.sum()),
                      input_sha256=digest(image), output_sha256=digest(result))
        result.save(folder / 'result.png')
        if mask is not None:
            mask.save(folder / 'mask.png')
        (folder / 'step.json').write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
        # Commit only after all execution and validation has succeeded.
        self.history = self.history[:self.cursor + 1] + [dict(image=result.copy(), **record)]
        self.cursor += 1
        self.revision += 1
        self.pending = self.question = None
        self.dialogue.append(dict(role='assistant', content=details.get('message', 'Änderung angewendet.')))
        return record

    def control(self, action):
        if not self.history:
            raise ValueError('Zuerst ein Bild laden.')
        target = {'undo': self.cursor - 1, 'redo': self.cursor + 1, 'reset': 0}.get(action)
        if target is None or not 0 <= target < len(self.history):
            raise ValueError('Dieser Verlaufsschritt ist nicht verfügbar.')
        self.cursor = target
        self.revision += 1
        self.pending = self.question = None
        self.dialogue.append(dict(role='assistant', content={'undo': 'Letzten Schritt zurückgenommen.',
                             'redo': 'Schritt wiederhergestellt.', 'reset': 'Original wiederhergestellt.'}[action]))

    def export(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.current.save(path, format='PNG')
        path.with_suffix('.json').write_text(json.dumps(dict(transformations=self.transformations,
            dialogue=self.dialogue), ensure_ascii=False, indent=2), encoding='utf-8')
        return path
