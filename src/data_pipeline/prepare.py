"""Incremental SQLite manifest; originals are always opened read-only."""
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time
import math
from datetime import datetime,timezone

from PIL import Image, ImageDraw
from src.face_retrieval.dataset import EXTENSIONS, read_rgb, signature
from .quality import DEFAULTS, assess

ROOT = Path(__file__).resolve().parents[2]


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    temporary.replace(path)


class LandmarkWorker:
    def __init__(self, hand_model=None):
        self.hand_model=hand_model
        import importlib.util
        python = Path(sys.executable) if importlib.util.find_spec('mediapipe') else (
            ROOT/'src/landmarks/.venv'/('Scripts/python.exe' if os.name=='nt' else 'bin/python'))
        if not python.is_file():
            raise ValueError('MediaPipe-Umgebung fehlt: python -m src.landmarks.setup')
        self.log = (ROOT/'.cache/quality-worker.log')
        self.log.parent.mkdir(exist_ok=True)
        self.stderr = self.log.open('a',encoding='utf-8')
        self.process = subprocess.Popen([str(python),'-u','-m','src.data_pipeline.worker'],cwd=ROOT,
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.stderr,text=True,encoding='utf-8')

    def __call__(self, path):
        if self.process.poll() is not None:raise RuntimeError(f'Landmarkenprozess beendet. Siehe {self.log}')
        try:
            self.process.stdin.write(json.dumps(dict(path=str(path),hand_model=self.hand_model))+'\n')
            self.process.stdin.flush()
        except OSError as error:raise RuntimeError(f'Landmarkenprozess nicht erreichbar. Siehe {self.log}') from error
        line = self.process.stdout.readline()
        if not line: raise RuntimeError(f'Landmarkenprozess beendet. Siehe {self.log}')
        result=json.loads(line)
        if result.get('infrastructure_error'):
            raise RuntimeError('Modell konnte nicht initialisiert werden; keine Bildentscheidung: '+result['infrastructure_error'])
        return result

    def close(self):
        try:self.process.stdin.close()
        except OSError:pass
        try: self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            self.process.wait(timeout=5)
        self.stderr.close()


def load_manifest(output):
    return json.loads((Path(output)/'manifest.json').read_text(encoding='utf-8'))


def prepare(root, output, *, config=None, limit=None, rebuild=False, detector=None, progress=print):
    root, output = Path(root).expanduser().resolve(), Path(output).expanduser().resolve()
    if not root.is_dir(): raise ValueError(f'Bildordner fehlt: {root}')
    if output.is_relative_to(root): raise ValueError('Ausgabeordner muss außerhalb des Originalbestandes liegen.')
    if limit is not None and (type(limit) is not int or limit < 1): raise ValueError('Limit muss positiv sein.')
    supplied=config or {}
    if not isinstance(supplied,dict) or not set(supplied)<=set(DEFAULTS):raise ValueError('Unbekannte Qualitätskonfiguration.')
    config = dict(DEFAULTS,**supplied)
    for key,value in config.items():
        if key in ('require_occlusion_check','segment_occlusions','review_glasses'):
            if type(value) is not bool:raise ValueError(key+' muss boolesch sein.')
        elif key=='hand_model':
            if value is not None and (not isinstance(value,str) or not Path(value).is_file()):
                raise ValueError('hand_model muss auf ein vorhandenes lokales .task-Modell zeigen.')
        elif isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<0:
            raise ValueError('Ungültiger Qualitätsgrenzwert: '+key)
    # Include code and model identity, so a filter update invalidates old decisions.
    model = ROOT/'src/landmarks/models/face_landmarker.task'
    semantic_weights=None
    if config['segment_occlusions']:
        from .occlusion import semantic_identity
        semantic_weights=semantic_identity()
    version = signature(dict(config=config, code=hashlib.sha256(Path(__file__).with_name('quality.py').read_bytes()).hexdigest(),
                            semantic_weights=semantic_weights,
                            occlusion_code=hashlib.sha256(Path(__file__).with_name('occlusion.py').read_bytes()).hexdigest(),
                            hand_model=hashlib.sha256(Path(config['hand_model']).read_bytes()).hexdigest() if config['hand_model'] else None,
                            detector_code=hashlib.sha256((ROOT/'src/landmarks/detector.py').read_bytes()).hexdigest(),
                            detector_environment=hashlib.sha256((ROOT/'src/landmarks/uv.lock').read_bytes()).hexdigest(),
                            model=hashlib.sha256(model.read_bytes()).hexdigest() if model.exists() else 'missing'))
    output.mkdir(parents=True,exist_ok=True)
    db = sqlite3.connect(output/'manifest.sqlite',timeout=5)
    db.execute('CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)')
    db.execute('CREATE TABLE IF NOT EXISTS images (path TEXT PRIMARY KEY, record TEXT NOT NULL)')
    saved_root = db.execute("SELECT value FROM meta WHERE key='root'").fetchone()
    if saved_root and saved_root[0]!=str(root):
        db.close()
        raise ValueError('Dieser Cache gehört zu einem anderen Bildordner; anderen Ausgabeordner verwenden.')
    db.execute("INSERT OR REPLACE INTO meta VALUES ('root',?)",(str(root),));db.commit()
    paths = sorted(p for p in root.rglob('*') if p.is_file() and not p.is_symlink() and p.suffix.lower() in EXTENSIONS)
    paths = [p for p in paths if p.resolve().is_relative_to(root)]
    if not paths:
        db.close();raise ValueError('Keine Bilddateien gefunden.')
    all_rel = {p.relative_to(root).as_posix() for p in paths}
    selected = paths if limit is None else paths[:limit]
    counts = dict(discovered=len(paths),selected=len(selected),filtered=0,cache_hits=0,metadata_only=0,errors=0)
    worker = None
    semantic = None
    started = time.perf_counter()
    try:
        if config['segment_occlusions']:
            from .occlusion import SemanticOcclusions
            semantic=SemanticOcclusions(identity=semantic_weights)
        for index,path in enumerate(selected):
            relative = path.relative_to(root).as_posix()
            stat = path.stat()
            previous = db.execute('SELECT record FROM images WHERE path=?',(relative,)).fetchone()
            previous = json.loads(previous[0]) if previous else None
            same_config = previous and previous.get('filter_version')==version and not rebuild
            if same_config and previous.get('bytes')==stat.st_size and previous.get('mtime_ns')==stat.st_mtime_ns:
                counts['cache_hits']+=1
                continue
            sha = hashlib.sha256()
            with path.open('rb') as stream:
                for block in iter(lambda:stream.read(1024*1024),b''): sha.update(block)
            fingerprint = sha.hexdigest()
            if same_config and previous.get('sha256')==fingerprint:
                record = dict(previous,mtime_ns=stat.st_mtime_ns,bytes=stat.st_size)
                counts['metadata_only']+=1
            else:
                record = dict(id=signature(relative)[:24],relative_path=relative,sha256=fingerprint,
                              bytes=stat.st_size,mtime_ns=stat.st_mtime_ns,filter_version=version)
                try:
                    image = read_rgb(path)
                    if detector is None and worker is None: worker = LandmarkWorker(config['hand_model'])
                    detection = (detector or worker)(path)
                    if config['segment_occlusions'] and not detection.get('error'):
                        detection.setdefault('occlusions',{})['semantic']=semantic(image,detection)
                    record.update(size=list(image.size),**assess(image,detection,config))
                except (OSError,ValueError,Image.DecompressionBombError) as error:
                    record.update(status='rejected',reasons=['unreadable_image'],preferences=[],error=str(error),size=None)
                    counts['errors']+=1
                counts['filtered']+=1
            db.execute('INSERT OR REPLACE INTO images VALUES (?,?)',(relative,json.dumps(record,ensure_ascii=False,allow_nan=False)))
            db.commit()  # A completed image survives interruption.
            progress(f'Qualitätsprüfung {index+1}/{len(selected)}: {relative} ({record["status"]})')
        records=[]
        for (encoded,) in db.execute('SELECT record FROM images ORDER BY path'):
            record=json.loads(encoded)
            if record['relative_path'] not in all_rel:continue
            if record.get('filter_version')!=version:
                # A limited run after a filter change must not publish old
                # decisions as if they were produced by the new configuration.
                record.update(automatic_status_previous=record['status'],status='review',
                    preferences=[*record.get('preferences',[]),'filter_config_outdated'])
            # Raw 478-point detections remain in SQLite. Loading them for every
            # image into one JSON manifest would consume gigabytes at FFHQ scale.
            record.pop('landmarks',None)
            records.append(record)
        overrides = {}
        override_path = output/'overrides.csv'
        if override_path.exists():
            with override_path.open(encoding='utf-8-sig',newline='') as stream:
                for row in csv.DictReader(stream):
                    if row['status'] not in ('accepted','rejected','review'): raise ValueError('Ungültiger manueller Status.')
                    overrides[row['id']] = row
        hashes = {}
        for record in records:
            if record['id'] in overrides:
                row = overrides[record['id']]
                record.update(automatic_status=record['status'],status=row['status'],manual_reason=row.get('reason',''))
                if record.get('size') is None and row['status']=='accepted': raise ValueError('Unlesbares Bild kann nicht akzeptiert werden.')
            sha = record['sha256']
            if sha in hashes:
                record.update(status='rejected',duplicate_of=hashes[sha],reasons=[*record.get('reasons',[]),'duplicate_content'])
            elif record['status']!='rejected': hashes[sha] = record['id']
        counts.update(seconds=time.perf_counter()-started,statuses=dict(Counter(r['status'] for r in records)),
                      reasons=dict(Counter(reason for r in records for reason in r.get('reasons',[])+r.get('preferences',[]))))
        manifest = dict(schema_version=1,root=str(root),filter_config=config,filter_version=version,
                        partial=limit is not None and limit<len(paths),images=records,
                        fingerprint=signature([(r['id'],r['sha256'],r['status']) for r in records]),statistics=counts)
        atomic_json(output/'manifest.json',manifest)
        atomic_json(output/'statistics.json',counts)
        (output/'runs').mkdir(exist_ok=True)
        atomic_json(output/'runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')+'.json'),counts)
        for status in ('accepted','rejected','review'):
            rows = [r for r in records if r['status']==status]
            with (output/(status+'.csv')).open('w',encoding='utf-8-sig',newline='') as stream:
                fields = ['id','relative_path','status','sha256','yaw','pitch','roll','reasons','preferences']
                writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
            sheet=Image.new('RGB',(800,230*max(1,(min(len(rows),20)+4)//5)),'white');draw=ImageDraw.Draw(sheet)
            for i,r in enumerate(rows[:20]):
                try:
                    thumb=read_rgb(root/r['relative_path']);thumb.thumbnail((152,180))
                    x,y=(i%5)*160,(i//5)*230;sheet.paste(thumb,(x,y))
                    draw.text((x+3,y+182),r['relative_path'][-24:],fill='black')
                    draw.text((x+3,y+198),', '.join(r.get('reasons',[])+r.get('preferences',[]))[:24],fill='black')
                except (OSError,ValueError): pass
            sheet.save(output/(status+'-contact.png'))
        progress(json.dumps(counts,ensure_ascii=False))
        return manifest
    finally:
        if worker: worker.close()
        db.close()
