"""One image history, independent of notebook UI and language/model backends."""
from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path
import time
import secrets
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
        self.detect = detect if detect is not None else detect_landmarks
        self._landmark_cache={}
        self.masks = masks if masks is not None else MaskProvider(landmark_detector=self.landmarks)
        self.inpainter = inpainter

    def landmarks(self,image):
        key=digest(image)
        if key not in self._landmark_cache:
            value=self.detect(image)
            if len(self._landmark_cache)>=4:self._landmark_cache.pop(next(iter(self._landmark_cache)))
            self._landmark_cache[key]=deepcopy(value)
        return deepcopy(self._landmark_cache[key])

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
        points = np.asarray(self.landmarks(image)['pixel_xy'])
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
            detection = self.landmarks(image)
            if feature == 'face':
                from src.experimental_lab.geometry import face_regions,protection
                kwargs={}
                if plan['decision']['action']['operation'] in ('forehead_width','forehead_height'):
                    segmenter=self.masks.get_segmenter()
                    kwargs=dict(labels=segmenter.segment(image,require_single=True,face_landmarks=detection['pixel_xy']),
                                names=segmenter.parser.label_names,require_hairline=True)
                regions,_=face_regions(detection['pixel_xy'],image.size,**kwargs)
                for region in regions.values():
                    region['protected_polygons']=protection(detection['pixel_xy'])
                    points=np.asarray(detection['pixel_xy'])
                    region['protection_fade_px']=max(8.,float(np.linalg.norm(points[234]-points[454]))*.08)
                annotations,failures={'face':regions},{}
            else:
                annotations, failures = build_annotations(detection['pixel_xy'], image.size, (feature,))
            if feature not in annotations:
                raise ValueError(f'Keine gültigen Landmarken für {feature}: {failures}')
            recipe = dict(schema_version=1, feature=feature, image_size=list(image.size),
                          image_sha256=fingerprint(image))
            recipe['eyes' if feature == 'eyes' else 'regions'] = annotations[feature]
            path = folder / 'annotation.json'
            path.write_text(json.dumps(recipe), encoding='utf-8')
            paths = [path]
        outcome = execute(plan['warping_decision'], source, paths, output=folder / 'warp',capture_map=True)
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
        self.interpretations = []
        self.variants = None
        self.queued = []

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
        self.interpretations = []
        self.variants = None
        self.queued = []

    def interpret(self, text):
        if not isinstance(text, str) or not text.strip():
            raise ValueError('Bitte einen Änderungswunsch eingeben.')
        from .language import GermanInterpreter,control
        command=control(text)
        if command:
            self.dialogue.append(dict(role='user',content=text))
            self.control(command)
            return dict(executable=False,decision=None)
        self.pending = None
        self.queued = []
        self.dialogue.append(dict(role='user', content=text))
        from .dialogue_policy import capability_query,capability_help,replaces_question,complete_wish,request_clauses,interpret_checked,scope_issue
        if capability_query(text):
            decision=dict(schema_version=1,status='help',action=None,reason='capabilities',question=None)
            self.question=None
            self.last_details=dict(source='live-capability-catalog')
            self.dialogue.append(dict(role='assistant',content=capability_help(text)))
            return plan_for(decision)
        if self.question and replaces_question(text,self.question[0]):
            self.question=None
        user_request=text if self.question is None else self.question[0]+'\n'+text
        if self.question:
            import re
            from .language import plain
            if re.fullmatch(r'ja(?: bitte)?[.! ]*',plain(text).strip()) and re.search(r'soll.*(?:beiden seiten|beidseitig|gesamte kontur)',plain(self.question[1])):
                user_request+='\nBestätigt: beide Seiten der gesamten Kontur.'
        request = text if self.question is None else (
            f'Ursprünglicher Wunsch: {self.question[0]}\n'
            f'Rückfrage: {self.question[1]}\nAntwort: {text}')
        if self.engine is None:
            last=self.history[self.cursor].get('decision') if self.history else None
            import re
            # Validate every clause before executing any of them. Each accepted
            # clause remains one history step and receives fresh current masks.
            local=GermanInterpreter()
            request=text if self.question is None else self.question[0]+' '+text
            clauses=request_clauses(request)
            parsed=[local.interpret(clause,last['action'] if last else None) for clause in clauses]
            if len(parsed)>1:
                if all(item[0]['status']=='edit' for item in parsed):
                    decision,details=parsed[0]
                    self.queued=[item[0] for item in parsed[1:]]
                    details=dict(details,validated_clauses=len(parsed))
                else:
                    from .language import clarification
                    decision=clarification('Bitte die Änderungen einzeln und mit einer eindeutigen Richtung nennen.','multiple_changes')
                    details=dict(interpreter='german-controls-v1',validated_clauses=0)
            else:decision,details=local.interpret(request,last['action'] if last else None)
        else:
            last=self.history[self.cursor].get('decision') if self.history else None
            context=('Letzter bestätigter Auftrag (nur Kontext, nicht erneut ausführen): '
                     +json.dumps(last['action'],ensure_ascii=False)+'\nNeuer Wunsch: ') if last and self.question is None and not complete_wish(text) else ''
            import re
            clauses=request_clauses(request) if self.question is None else [request]
            if len(clauses)>6:raise ValueError('Bitte höchstens sechs Änderungen gemeinsam nennen.')
            interpreted=[interpret_checked(self.engine,context+clause,user_request if self.question else clause) for clause in clauses]
            # Validate every model answer BEFORE any tool executes. If any
            # clause needs clarification, the entire compound request waits.
            validated=[plan_for(value) for value,_ in interpreted]
            if len(interpreted)>1 and not all(plan['executable'] for plan in validated):
                from .language import clarification
                decision=next((value for value,_ in interpreted if value['status']=='clarify'),
                    clarification('Bitte die Änderungen einzeln und eindeutig nennen. Es wurde noch nichts verändert.','multiple_changes'))
                details=dict(clause_details=[detail for _,detail in interpreted],validated_clauses=0)
            else:
                decision,details=interpreted[0]
                self.queued=[value for value,_ in interpreted[1:]]
                if len(interpreted)>1:details=dict(details,validated_clauses=len(interpreted),clause_details=[detail for _,detail in interpreted])
        if self.engine is None:
            issue=scope_issue(user_request,decision)
            if issue:
                from .language import clarification
                decision=clarification(issue[1],issue[0])
                details=dict(details,scope_rejected=True)
        plan = plan_for(decision)
        self.last_details = deepcopy(details)
        self.interpretations.append(deepcopy(dict(text=text,user_request=user_request,decision=decision,details=details)))
        if plan['executable']:
            self.question = None
            return self.prepare(decision,keep_queue=True,interpretation=details)
        question = decision.get('question')
        self.question = (user_request, question) if decision['status'] == 'clarify' else None
        message = question or ('Keine Bildänderung angefordert.' if decision['status'] == 'noop'
                              else capability_help(text))
        self.dialogue.append(dict(role='assistant', content=message))
        return plan

    def prepare(self, decision, *, mask=None, recipes=(),keep_queue=False,interpretation=None):
        if not keep_queue:self.queued=[]
        self.pending = None
        self.variants = None
        plan = plan_for(decision)
        if not plan['executable']:
            raise ValueError('Dieser Auftrag enthält keine ausführbare Änderung.')
        image = self.current
        if plan['tool']=='warp' and not recipes:
            from src.landmarks.mapping import FEATURES
            action=plan['decision']['action']
            if action['region'] not in (*FEATURES,'ears','face'):
                raise ValueError('Für diesen Bereich fehlen automatische Konturen. Bitte die vorhandenen manuellen Editoren verwenden.')
            from src.face_actions.contract import FACE_OPERATIONS
            if action['region']=='face' and action['operation'] not in FACE_OPERATIONS:
                raise ValueError('Bitte einen der lokalen Kiefer-, Wangen-, Kinn- oder Stirnregler wählen.')
        preview = None
        if plan['tool'] == 'warp' and plan['decision']['action']['region'] == 'ears' and not recipes:
            recipes, preview = self.tools.prepare_ears(image, plan, self.workspace / 'proposals' / uuid4().hex)
        if plan['tool'] != 'warp':
            mask = self.tools.mask(image, plan) if mask is None else mask
            mask = validate_mask(mask, image.size).copy()
        self.pending = dict(plan=deepcopy(plan), revision=self.revision, image_sha256=digest(image),
                            mask=mask, recipes=tuple(recipes), geometry_preview=preview,interpretation=deepcopy(interpretation))
        return plan

    def prepare_next(self):
        if not self.queued:return None
        return self.prepare(self.queued.pop(0),keep_queue=True,interpretation=self.last_details)

    def prepare_inpainting(self, *, region, operation, prompt, mask, parameters=None,
                           negative_prompt='different person, distorted face, artifacts'):
        """Existing manual presets share the same state, without extending Qwen's contract."""
        from src.appearance.packages import request_for
        self.pending = None
        self.variants=None
        self.queued=[]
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
        started = time.perf_counter()
        progress('Bildänderung wird ausgeführt …')
        if plan['tool'] == 'warp':
            result, details = self.tools.warp(image, plan, folder, pending['recipes'])
            from .dialogue_policy import edit_feedback
            details=dict(details,engine_message=details.get('message'))
            details['message']=edit_feedback(plan['decision']['action'],details)
        elif plan['tool'] == 'color':
            result = recolor(image, mask, **plan['job']['parameters'])
            details = dict(message='Farbänderung angewendet.', parameters=plan['job']['parameters'])
        else:
            result, details = self.tools.inpaint(image, mask, plan, folder, progress)
        geometry = None
        if plan['tool']=='warp' and details.get('inverse_map'):
            from .geometry import compose
            previous=self.history[self.cursor].get('geometry')
            reference=previous['reference'] if previous else image
            with np.load(details['inverse_map'],allow_pickle=False) as data:
                result,field=compose(reference,previous['field'] if previous else None,data['roi'],data['sx'],data['sy'],image)
            geometry=dict(reference=reference,field=field)
            details=dict(details,resampling='composed_backward_maps_one_texture_sample')
        return self._commit(result,details,plan,mask,folder,time.perf_counter()-started,geometry)

    def _commit(self,result,details,plan,mask,folder,seconds,geometry=None):
        image=self.current
        if not isinstance(result, Image.Image) or result.mode != 'RGB' or result.size != image.size:
            raise ValueError('Das Werkzeug lieferte ein ungültiges Bild.')
        changed = np.any(np.asarray(image) != np.asarray(result), axis=2)
        if mask is not None and np.any(changed & (np.asarray(mask) == 0)):
            raise ValueError('Das Werkzeug hat Pixel außerhalb der Maske verändert.')
        if not changed.any():
            raise ValueError('Keine Pixeländerung; es wird kein erfolgreicher Schritt gespeichert.')
        record = dict(id=uuid4().hex,decision=plan['decision'], details=details, changed_pixels=int(changed.sum()),
                      interpretation=deepcopy(self.pending.get('interpretation')) if self.pending else None,
                      seconds=seconds,method=plan['tool'],
                      user_instruction=next((x['content'] for x in reversed(self.dialogue) if x['role']=='user'),None),
                      requested_intensity=plan['decision'].get('action',{}).get('intensity'),input_revision=self.revision,
                      input_sha256=digest(image), output_sha256=digest(result))
        if mask is not None:
            record['mask']=dict(sha256=digest(mask),size=list(mask.size),nonzero_pixels=int((np.asarray(mask)>0).sum()))
        record['artifact_folder']=str(folder.resolve())
        result.save(folder / 'result.png')
        if mask is not None:
            mask.save(folder / 'mask.png')
        (folder / 'step.json').write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
        # Commit only after all execution and validation has succeeded.
        self.history = self.history[:self.cursor + 1] + [dict(image=result.copy(), geometry=geometry, **record)]
        self.cursor += 1
        self.revision += 1
        self.pending = self.question = None
        self.variants=None
        self.dialogue.append(dict(role='assistant', content=details.get('message', 'Änderung angewendet.')))
        return record

    def generate_variants(self, *, count=3, reviewed=False, progress=lambda message:None, cancelled=lambda:False):
        from src.appearance.variants import seeds_for
        pending=self.pending
        if pending is None or pending['plan']['tool']!='inpaint':raise ValueError('Zuerst einen generativen Auftrag vorbereiten.')
        if not reviewed:raise ValueError('Zuerst die Maske prüfen und bestätigen.')
        if pending['revision']!=self.revision or pending['image_sha256']!=digest(self.current):raise ValueError('Veralteter Bildstand.')
        seeds=seeds_for(secrets.randbelow(2**32),count)
        base=self.current; candidates=[];errors=[]
        group=uuid4().hex
        for index,seed in enumerate(seeds):
            if cancelled():break
            plan=deepcopy(pending['plan']);plan['job']['parameters']['seed']=seed
            folder=self.workspace/'variants'/group/str(seed);folder.mkdir(parents=True)
            started=time.perf_counter()
            try:
                progress(f'Variante {index+1}/{count} wird erzeugt …')
                result,details=self.tools.inpaint(base.copy(),pending['mask'].copy(),plan,folder,progress)
                if result.mode!='RGB' or result.size!=base.size:raise ValueError('Ungültige Bildvariante.')
                changed=np.any(np.asarray(result)!=np.asarray(base),axis=2)
                if np.any(changed & (np.asarray(pending['mask'])==0)):raise ValueError('Variante überschreitet die Maske.')
                if not changed.any():raise ValueError('Variante enthält keine Änderung.')
                candidates.append(dict(id=uuid4().hex,image=result.copy(),details=details,plan=plan,
                                       folder=folder,seconds=time.perf_counter()-started,seed=seed))
            except Exception as error:errors.append(dict(seed=seed,error=str(error)))
        if cancelled():
            self.variants=None
            return dict(cancelled=True,count=0,errors=errors)
        if not candidates:raise ValueError('Keine Variante erzeugt: '+'; '.join(e['error'] for e in errors))
        diversity=[]
        region=np.asarray(pending['mask'])>0
        for i,a in enumerate(candidates):
            for b in candidates[i+1:]:
                diff=abs(np.asarray(a['image']).astype(float)-np.asarray(b['image']).astype(float))
                diversity.append(dict(a=a['seed'],b=b['seed'],masked_mae=float(diff[region].mean()),identical=not diff.any()))
        self.variants=dict(id=group,revision=self.revision,image_sha256=digest(base),mask=pending['mask'].copy(),
                           candidates=candidates,errors=errors,seeds=seeds,diversity=diversity)
        return dict(count=len(candidates),errors=errors,seeds=seeds)

    def select_variant(self,ident,group):
        batch=self.variants
        if batch is None or batch['id']!=group or batch['revision']!=self.revision or batch['image_sha256']!=digest(self.current):
            raise ValueError('Varianten gehören nicht mehr zum aktuellen Bildstand.')
        candidate=next((c for c in batch['candidates'] if c['id']==ident),None)
        if candidate is None:raise ValueError('Unbekannte Variante.')
        details=dict(candidate['details'],seed=candidate['seed'],candidate_seeds=batch['seeds'],
                     candidate_diversity=batch['diversity'],
                     message='Ausgewählte Variante übernommen.')
        return self._commit(candidate['image'],details,candidate['plan'],batch['mask'],candidate['folder'],candidate['seconds'])

    def control(self, action):
        if not self.history:
            raise ValueError('Zuerst ein Bild laden.')
        target = {'undo': self.cursor - 1, 'redo': self.cursor + 1, 'reset': 0}.get(action)
        if target is None or not 0 <= target < len(self.history):
            raise ValueError('Dieser Verlaufsschritt ist nicht verfügbar.')
        self.cursor = target
        self.revision += 1
        self.pending = self.question = None
        self.variants=None
        self.queued=[]
        self.dialogue.append(dict(role='assistant', content={'undo': 'Letzten Schritt zurückgenommen.',
                             'redo': 'Schritt wiederhergestellt.', 'reset': 'Original wiederhergestellt.'}[action]))

    def export(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.current.save(path, format='PNG')
        path.with_suffix('.json').write_text(json.dumps(dict(transformations=self.transformations,
            dialogue=self.dialogue,interpretations=self.interpretations), ensure_ascii=False, indent=2), encoding='utf-8')
        return path

    def export_bundle(self):
        from zipfile import ZipFile,ZIP_DEFLATED
        if not self.history:raise ValueError('Zuerst ein Bild laden.')
        stream=BytesIO()
        history=list(self.history[:self.cursor+1])
        dialogue=deepcopy(self.dialogue)
        with ZipFile(stream,'w',ZIP_DEFLATED) as archive:
            for index,item in enumerate(history):
                data=BytesIO();item['image'].save(data,format='PNG');archive.writestr(f'{index:03d}.png',data.getvalue())
                folder=item.get('artifact_folder')
                if folder and (Path(folder)/'mask.png').is_file():archive.write(Path(folder)/'mask.png',f'masks/{index:03d}.png')
                field=item.get('details',{}).get('inverse_map')
                if field and Path(field).is_file():archive.write(field,f'geometry/{index:03d}.npz')
            archive.writestr('history.json',json.dumps(dict(schema_version=1,dialogue=dialogue,interpretations=deepcopy(self.interpretations),
                steps=[{k:v for k,v in item.items() if k not in ('image','geometry')} for item in history]),
                ensure_ascii=False,indent=2))
        return stream.getvalue()
