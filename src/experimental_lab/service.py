"""Experimental geometry and candidate selection share one local working image."""
import base64
from io import BytesIO
import json
import math
from pathlib import Path
import secrets
import time
import traceback
from uuid import uuid4
from zipfile import ZipFile
import numpy as np
from PIL import Image

from src.appearance.service import AppearanceService,digest,read_mask,save_result,json_file
from src.appearance.masks import detect_landmarks,validate_mask
from src.appearance.packages import request_for,write_request
from src.appearance.variants import seeds_for,write_batch
from src.warping.common.deformation import warp_regions
from src.warping.common.model import validate_region
from .geometry import FEATURES,controls,face_regions,ear_regions,protection,class_mask
from .masks import TASKS,support,glasses_support


class LabService(AppearanceService):
    def segmentation(self,entry):
        cached=entry.get('lab_labels')
        if cached and cached[0]==entry['revision']:return cached[1:]
        self.provider.get_segmenter()
        labels=self.provider.segmenter.segment(entry['base'],require_single=True,
            face_landmarks=self.landmarks(entry)['pixel_xy'])
        names=tuple(self.provider.segmenter.parser.label_names)
        entry['lab_labels']=(entry['revision'],np.asarray(labels),names)
        return np.asarray(labels),names

    def landmarks(self,entry):
        cached=entry.get('lab_landmarks')
        if not cached or cached[0]!=entry['revision']:
            cached=(entry['revision'],detect_landmarks(entry['base']));entry['lab_landmarks']=cached
        return cached[1]

    def submit_lab(self,payload):
        if any(key.startswith('_') for key in payload):raise ValueError('Interne Felder sind nicht erlaubt.')
        if payload.get('action') not in ('geometry_prepare','geometry_apply','lab_mask','variants','variants_export','variants_import','variant_select'):
            raise ValueError('Unbekannter Laborauftrag.')
        entry=self.entry(payload.get('image_id'))
        with self.lock:
            if entry['busy']:raise ValueError('Laufenden Auftrag abwarten.')
            if payload.get('revision')!=entry['revision']:raise ValueError('Veralteter Bildstand. Neu vorbereiten.')
            entry['busy']=True;ident=uuid4().hex
            self.jobs[ident]=dict(id=ident,status='running',started=time.monotonic(),phase='Laborauftrag vorbereiten',action=payload['action'])
        self.pool.submit(self._run_lab,ident,entry,dict(payload));return dict(id=ident)

    def checked_geometry(self,entry,payload):
        stored=entry.get('lab_geometry')
        if not stored or stored['revision']!=entry['revision'] or payload.get('revision')!=entry['revision']:
            raise ValueError('Landmarken für diesen Bildstand neu vorbereiten.')
        given=payload.get('regions')
        if not isinstance(given,dict) or set(given)!=set(stored['regions']):raise ValueError('Landmarkenbereiche stimmen nicht überein.')
        spec=FEATURES[stored['feature']][1];regions={}
        for name,value in given.items():
            if not isinstance(value,dict) or set(value)!={'points'}:raise ValueError('Nur geordnete Landmarkenpunkte angeben.')
            region=dict(points=np.asarray(value['points'],dtype=float).tolist(),support_scale=1.)
            validate_region(region,spec,entry['base'].size)
            region['protected_polygons']=stored['protected_polygons']
            regions[name]=region
        return stored,regions

    def review_geometry(self,payload):
        if payload.get('confirmed') is not True:raise ValueError('Landmarken sichtbar prüfen und bestätigen.')
        entry=self.entry(payload.get('image_id'))
        with self.lock:
            if entry['busy']:raise ValueError('Laufenden Auftrag abwarten.')
            stored,regions=self.checked_geometry(entry,payload)
            token=secrets.token_urlsafe(24)
            entry['geometry_review']=dict(token=token,regions=regions,revision=entry['revision'])
            return dict(review_token=token,message='Genau diese Landmarken sind bestätigt.')

    def check_protected(self,entry,mask):
        protected=entry.get('lab_protected')
        if protected and protected[0]==entry['revision'] and np.any((np.asarray(mask)>0)&(np.asarray(protected[1])>0)):
            kind='Augen' if entry.get('lab_protection_kind')=='eyes' else 'vorhandene Haare'
            raise ValueError(f'Die Bearbeitungsmaske übermalt geschützte {kind}. Dort radieren oder einen anderen Bearbeitungsmodus wählen.')

    def review_mask(self,payload):
        entry=self.entry(payload.get('image_id'))
        self.check_protected(entry,read_mask(payload.get('mask'),entry['base'].size))
        return super().review_mask(payload)

    def require_mask_review(self,entry,mask,payload):
        protected=entry.get('lab_protected')
        if payload.get('operation')=='add_glasses' and (not protected or
            protected[0]!=entry['revision'] or entry.get('lab_protection_kind')!='eyes'):
            raise ValueError('Für Brille hinzufügen zuerst die passende Maske mit Augenschutz neu vorbereiten. Eine beliebige übermalte Augenmaske reicht dafür nicht.')
        self.check_protected(entry,mask)
        reviewed=entry.get('mask_review') or {}
        if (payload.get('review_token')!=reviewed.get('token') or not reviewed or
            reviewed.get('revision')!=entry['revision'] or reviewed.get('image_sha256')!=digest(entry['base']) or
            reviewed.get('mask_sha256')!=digest(mask)):
            raise ValueError('Im Labor jede konkrete Bearbeitungsmaske zuerst prüfen und bestätigen.')

    def _run(self,job_id,entry,payload):
        super()._run(job_id,entry,payload)
        if self.jobs[job_id]['status']=='done' and payload['action'] in ('mask','adopt','reset'):
            entry['lab_protected']=None

    def _run_lab(self,ident,entry,payload):
        try:
            action=payload['action']
            if payload['revision']!=entry['revision']:raise ValueError('Bildstand geändert.')
            self.jobs[ident]['phase']=('MediaPipe und Haar-/Ohrsegmentierung auf CPU (erster Aufruf lädt Modelle)' if
                action=='geometry_prepare' and payload.get('feature') in ('ears','forehead') else
                'MediaPipe-Gesichtskontur auf CPU' if action=='geometry_prepare' else
                'Experimentelle Maske auf CPU bestimmen' if action=='lab_mask' else
                'Warping und Differenz berechnen' if action=='geometry_apply' else
                'Variantenpakete und Bildbindung prüfen')
            if action=='geometry_prepare':outcome=self.prepare_geometry(entry,payload)
            elif action=='geometry_apply':outcome=self.apply_geometry(entry,payload,ident)
            elif action=='lab_mask':outcome=self.prepare_mask(entry,payload)
            elif action=='variant_select':outcome=self.select_variant(entry,payload)
            elif action=='variants_import':outcome=self.import_variants(entry,payload,ident)
            else:outcome=self.variants(entry,payload,ident,execute=action=='variants')
            with self.lock:self.jobs[ident].update(status='done',outcome=outcome)
        except Exception as error:
            with self.lock:self.jobs[ident].update(status='error',error=str(error),traceback=traceback.format_exc())
        finally:
            with self.lock:entry['busy']=False

    def prepare_geometry(self,entry,payload):
        feature=payload.get('feature')
        if feature not in FEATURES:raise ValueError('Unbekannter experimenteller Bereich.')
        points=self.landmarks(entry)['pixel_xy'];size=entry['base'].size
        if feature=='ears':
            labels,names=self.segmentation(entry);regions,meta=ear_regions(labels,names,size,float(np.asarray(points)[1,0]))
        elif feature=='forehead':
            labels,names=self.segmentation(entry)
            regions,meta=face_regions(points,size,labels=labels,names=names,require_hairline=True)
            hair=Image.fromarray(class_mask(labels,names,('hair',)).astype('uint8')*100)
            Image.composite(Image.new('RGB',size,'#4de7b0'),entry['base'],hair).save(entry['folder']/'hairline.png')
        else:regions,meta=face_regions(points,size)
        stored=dict(feature=feature,revision=entry['revision'],regions=regions,metadata=meta,
            protected_polygons=protection(points))
        entry['lab_geometry']=stored;entry['geometry_review']=None
        return dict(status='geometry',**stored,labels=FEATURES[feature][1].labels,
            controls=controls(feature,regions),message='Konturvorschlag bereit. Punkte im Bild prüfen, verschieben und bestätigen.')

    def apply_geometry(self,entry,payload,ident):
        stored,regions=self.checked_geometry(entry,payload);review=entry.get('geometry_review')
        if not review or review['token']!=payload.get('review_token') or review['regions']!=regions or review['revision']!=entry['revision']:
            raise ValueError('Genau diese Landmarken zuerst bestätigen.')
        side=payload.get('side','all');names=list(regions) if side=='all' else [side]
        if not set(names)<=set(regions):raise ValueError('Diese Bildseite ist nicht erkannt.')
        values=payload.get('parameters');limits={item['name']:item for item in controls(stored['feature'],regions)}
        if not isinstance(values,dict) or not values or not set(values)<=set(limits):raise ValueError('Ungültige Laborregler.')
        for key,value in values.items():
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not limits[key]['low']<=value<=limits[key]['high']:
                raise ValueError('Regler außerhalb des getesteten Wertebereichs: '+key)
        spec=FEATURES[stored['feature']][1];edits={name:spec.parameter_type(**values) for name in names}
        def progress(phase):self.jobs[ident]['phase']=phase
        result,mask,metrics=warp_regions(entry['base'],regions,edits,spec,fit_grid_step=4,progress=progress)
        request=dict(backend='experimental-warp-v1',feature=stored['feature'],revision=entry['revision'],
            image_sha256=digest(entry['base']),regions=regions,parameters=values,side=side,
            effective_geometry=metrics,metadata=stored['metadata'])
        run=entry['folder']/'runs'/uuid4().hex
        progress('Differenzbilder und Ergebnisdateien speichern')
        measured=save_result(run,entry['original'],entry['base'],mask,result,request,time.monotonic()-self.jobs[ident]['started'])
        entry['latest']=run
        return dict(status='edited',run_id=run.name,metrics=measured,request=request,message='Experimentelles Warping fertig. Differenz und wirksame Geometrie prüfen; Übernahme ist ein eigener Schritt.')

    def prepare_mask(self,entry,payload):
        task=TASKS.get(payload.get('task'))
        if task is None:raise ValueError('Unbekannte Aufgabe.')
        kind=task['mask'];protected=Image.new('L',entry['base'].size)
        if kind.startswith('beard-'):
            mask,meta=self.provider.generate(entry['base'],'beard',mode='create' if kind=='beard-create' else 'detect')
        elif kind=='glasses-create':
            mask,protected=glasses_support(self.landmarks(entry)['pixel_xy'],entry['base'].size,return_protected=True);meta={}
        elif kind=='manual':mask=Image.new('L',entry['base'].size);meta={}
        else:
            labels,names=self.segmentation(entry)
            center=float(np.asarray(self.landmarks(entry)['pixel_xy'])[1,0]) if kind=='extend-brows' else None
            mask,protected=support(labels,names,entry['base'].size,kind,reach=payload.get('reach',40),side=payload.get('side','all'),center_x=center);meta={}
        validate_mask(mask,entry['base'].size,allow_empty=kind=='manual').save(entry['folder']/'mask.png')
        protected.save(entry['folder']/'protected.png')
        entry['lab_protected']=(entry['revision'],protected)
        entry['lab_protection_kind']='eyes' if kind=='glasses-create' else 'hair'
        entry['mask_meta']=dict(meta,provider=meta.get('provider','experimental-farl-support-v1'),
            task=payload['task'],region=task['region'],revision=entry['revision'],mask_sha256=digest(mask),
            review_required=True,protected_pixels=int((np.asarray(protected)>0).sum()),
            protection_kind=entry['lab_protection_kind'],
            note='Ort und Fläche mit dem Pinsel zeichnen; die Position wird nicht geraten.' if kind=='manual' else
                'Experimenteller Maskenvorschlag: Fläche und geschützte Haare prüfen. Vor Anwendung bestätigen.')
        if kind=='glasses-create':
            entry['mask_meta'].update(provider='mediapipe-glasses-support-v2',
                note='Breite freie Fläche für Rahmen, Steg und Bügel; erkannte Augen bleiben geschützt. Augenlöcher und Brillenlage prüfen. Der Gesichtsausschnitt wird für SDXL vergrößert. Noch keine Garantie für einen vollständigen Rahmen.')
        if kind in ('glasses-detect','hat-detect'):
            entry['mask_meta'].update(confidence_status='unverified',existence_confirmed=False,
                note='Ungeprüfter Klassenmasken-Vorschlag, kein Nachweis des Merkmals. Der Segmentierer kann Haare als Hut verwechseln und dünne Brillen übersehen. Nur bei tatsächlich vorhandenem Merkmal und passender Fläche bestätigen; sonst Maske korrigieren oder verwerfen.')
        entry['mask_review']=None;entry['prepared_action']=None
        return dict(status='mask',mask=entry['mask_meta'],message=entry['mask_meta']['note'])

    def variants(self,entry,payload,ident,*,execute):
        mask=read_mask(payload.get('mask'),entry['base'].size);self.require_mask_review(entry,mask,payload)
        request=request_for(entry['base'],mask,payload.get('region'),payload.get('operation'),
            payload.get('prompt'),payload.get('parameters'),payload.get('negative_prompt',''))
        with self.lock:remote=self.remote
        if execute and remote is None:raise ValueError('SDXL verbinden oder drei Testpakete ohne GPU exportieren.')
        group_id=uuid4().hex;folder=entry['folder']/'groups'/group_id;folder.mkdir(parents=True)
        group=dict(group_id=group_id,revision=entry['revision'],image_sha256=digest(entry['base']),
            candidates=[],errors=[],requests=[],seeds=seeds_for(request['parameters']['seed']),selected=None,
            mask_origin=entry['mask_meta'])
        entry.setdefault('lab_groups',{})[group_id]=group
        paths=[]
        for index,seed in enumerate(group['seeds']):
            current=dict(request,parameters=dict(request['parameters'],seed=seed));group['requests'].append(current)
            paths.append(write_request(folder/f'request-{index+1}.zip',entry['base'],mask,current))
        write_batch(folder/'seed-requests.zip',paths)
        if execute:
            for index,(path,current) in enumerate(zip(paths,group['requests'])):
                def progress(phase):self.jobs[ident]['phase']=f'Variante {index+1}/3 · {phase}'
                try:
                    content=remote.run(path,progress)
                    outcome=self._import_result(entry,content,ident,expected=current,remote=remote,
                        review_token=payload.get('review_token'),set_latest=False)
                    group['candidates'].append(dict(outcome,seed=current['parameters']['seed'],index=index+1))
                except Exception as error:
                    group['errors'].append(dict(index=index+1,seed=current['parameters']['seed'],error=str(error)))
                    # Preserve finished candidates; do not retry an uncertain GPU job.
                    break
        self.save_group(entry,group)
        return dict(status='variants',group=group,message='Varianten bereit. Keine wurde automatisch übernommen.' if group['candidates'] else
            'Drei Testpakete vorbereitet. Noch kein Ergebnis erzeugt.' if not execute else 'Generierung unterbrochen; Fehlerdetails prüfen. Keine automatische Wiederholung.')

    def save_group(self,entry,group):json_file(entry['folder']/'groups'/group['group_id']/'group.json',group)

    def group(self,entry,ident):
        group=entry.get('lab_groups',{}).get(ident)
        if not group or group['revision']!=entry['revision'] or group['image_sha256']!=digest(entry['base']):
            raise ValueError('Variantengruppe gehört nicht zum aktuellen Bildstand.')
        return group

    def select_variant(self,entry,payload):
        group=self.group(entry,payload.get('group_id'))
        candidate=next((item for item in group['candidates'] if item['run_id']==payload.get('run_id')),None)
        if candidate is None:raise ValueError('Diese Variante gehört nicht zu dieser Gruppe.')
        entry['latest']=entry['folder']/'runs'/candidate['run_id'];group['selected']=candidate['run_id'];self.save_group(entry,group)
        return dict(candidate,message=f"Variante mit Seed {candidate['seed']} ausgewählt. Zum Arbeitsbild wird sie mit „Ergebnis übernehmen“.")

    def import_variants(self,entry,payload,ident):
        group=self.group(entry,payload.get('group_id'))
        if group['candidates']:raise ValueError('Diese Gruppe hat bereits Ergebnisse. Keine doppelten Importe.')
        content=base64.b64decode(payload.get('content',''),validate=True)
        if len(content)>64_000_000:raise ValueError('Ergebnispaket maximal 64 MB.')
        with ZipFile(BytesIO(content)) as archive:
            names=archive.namelist();required={'results.json','result-1.zip','result-2.zip','result-3.zip'}
            if set(names)!=required or len(names)!=4 or sum(i.file_size for i in archive.infolist())>64_000_000:
                raise ValueError('Vollständiges Paket mit drei Ergebnissen erwartet.')
            if archive.getinfo('results.json').file_size>8000:raise ValueError('Ergebnismanifest zu groß.')
            metadata=json.loads(archive.read('results.json'))
            if metadata.get('type')!='appearance-seed-results-v1':raise ValueError('Falsches Ergebnispaket.')
            for index,current in enumerate(group['requests']):
                outcome=self._import_result(entry,archive.read(f'result-{index+1}.zip'),ident,
                    expected=current,review_token=payload.get('review_token'),set_latest=False)
                group['candidates'].append(dict(outcome,seed=current['parameters']['seed'],index=index+1))
                self.save_group(entry,group)
        return dict(status='variants',group=group,message='Drei Ergebnisse importiert. Eine Variante auswählen; noch kein Arbeitsbild verändert.')

    def group_artifact(self,image_id,group_id,name):
        entry=self.entry(image_id)
        if group_id not in entry.get('lab_groups',{}) or name not in ('seed-requests.zip','group.json'):
            raise ValueError('Unbekannte Variantendatei.')
        return entry['folder']/'groups'/group_id/name

    def artifact(self,ident,name,run_id=None):
        if run_id is None and name in ('hairline.png','protected.png'):
            return self.entry(ident)['folder']/name
        return super().artifact(ident,name,run_id)
