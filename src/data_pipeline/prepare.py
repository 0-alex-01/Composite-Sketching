"""Incremental SQLite manifest; originals are always opened read-only."""
from collections import Counter
from collections import deque
from contextlib import closing
import csv
import hashlib
import json
from pathlib import Path
import sqlite3
import time
import math
from datetime import datetime,timezone

from PIL import Image, ImageDraw
from src.face_retrieval.dataset import EXTENSIONS, read_rgb, signature
from .quality import DEFAULTS
from .execution import LandmarkWorker,WorkerFleet,worker_settings,image_paths,WORKER_RUNTIME_VERSION

ROOT = Path(__file__).resolve().parents[2]


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    temporary.replace(path)


def load_manifest(output):
    return json.loads((Path(output)/'manifest.json').read_text(encoding='utf-8'))


def cache_paths(root, cache):
    """Keep matching legacy caches; isolate other image roots without moving data.

    Read SQLite ownership even when an interrupted first import has not yet
    published manifest.json. Selection itself never creates or modifies files.
    """
    root = Path(root).expanduser().resolve()
    cache = Path(cache)
    suffix = hashlib.sha256(str(root).encode()).hexdigest()[:16]
    prepared, index = cache/f'ffhq-{suffix}', cache/f'ffhq-index-{suffix}'
    if prepared.exists():
        return prepared, index
    legacy = cache/'ffhq'
    saved_root = None
    database = legacy/'manifest.sqlite'
    if database.is_file():
        with closing(sqlite3.connect(database.resolve().as_uri()+'?mode=ro', uri=True)) as db:
            if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='meta'").fetchone():
                row = db.execute("SELECT value FROM meta WHERE key='root'").fetchone()
                if row:
                    saved_root = row[0]
    if saved_root is None and (legacy/'manifest.json').is_file():
        saved_root = load_manifest(legacy)['root']
    if saved_root is None or saved_root == str(root):
        return legacy, cache/'ffhq-index'
    return prepared, index


def prepare(root, output, *, config=None, limit=None, rebuild=False, detector=None, progress=print,
            workers=1,batch_size=32,checkpoint_every=100,progress_every=100):
    """Bounded parallel filtering with a single writer; runtime knobs keep cache identity.

    Graceful interruption commits completed results. After a kernel/VM crash at
    most the uncommitted checkpoint and pending window need reprocessing.
    An injected detector must be thread-safe when workers > 1 is requested.
    """
    started=time.perf_counter()
    root, output = Path(root).expanduser().resolve(), Path(output).expanduser().resolve()
    if not root.is_dir(): raise ValueError(f'Bildordner fehlt: {root}')
    if output.is_relative_to(root): raise ValueError('Ausgabeordner muss außerhalb des Originalbestandes liegen.')
    if limit is not None and (type(limit) is not int or limit < 1): raise ValueError('Limit muss positiv sein.')
    supplied=config or {}
    if not isinstance(supplied,dict) or not set(supplied)<=set(DEFAULTS):raise ValueError('Unbekannte Qualitätskonfiguration.')
    config = dict(DEFAULTS,**supplied)
    for name,value,maximum in (('batch_size',batch_size,512),('checkpoint_every',checkpoint_every,10000),
                                ('progress_every',progress_every,10000)):
        if type(value) is not int or not 1<=value<=maximum:raise ValueError(f'{name} muss zwischen 1 und {maximum} liegen.')
    runtime=worker_settings(workers,semantic=config['segment_occlusions'])
    runtime['worker_runtime']=WORKER_RUNTIME_VERSION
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
        raise ValueError(f'Dieser Cache gehört zu einem anderen Bildordner. '
                         f'Gespeichert: {saved_root[0]} | Aktuell: {root} | Cache: {output}. '
                         'Passenden Bildordner einstellen oder einen anderen Ausgabeordner verwenden.')
    db.execute("INSERT OR REPLACE INTO meta VALUES ('root',?)",(str(root),));db.commit()
    progress(f'Filterversion: {WORKER_RUNTIME_VERSION} | Bei Timeout/Prozessabbruch einmaliger Neustart pro Bild.')
    progress('Bildbestand auflisten; bei vielen Drive-Dateien kann bereits dieser Schritt dauern …')
    discovery_started=time.perf_counter()
    try:paths=image_paths(root,EXTENSIONS)
    except BaseException:
        db.close();raise
    if not paths:
        db.close();raise ValueError('Keine Bilddateien gefunden.')
    all_rel = {p.relative_to(root).as_posix() for p in paths}
    selected = paths if limit is None else paths[:limit]
    counts = dict(discovered=len(paths),selected=len(selected),filtered=0,cache_hits=0,metadata_only=0,errors=0,
                  discovery_seconds=time.perf_counter()-discovery_started,runtime=runtime,
                  batch_size=batch_size,checkpoint_every=checkpoint_every,database_commits=0)
    progress(f'{len(paths)} Bilder gefunden | {runtime["workers"]} Filterprozesse | '
             f'{runtime["cpu_count"]} CPUs | Warteschlange maximal {batch_size} Bilder | Speicherung alle {checkpoint_every} Ergebnisse')
    if workers!='auto' and runtime['workers']!=workers:
        progress('Prozesszahl wegen CPU/RAM oder optionaler FACER-Prüfung begrenzt; Details stehen unter statistics.runtime.')
    fleet=None;pending=deque();finished=False
    dirty=0;last_report=time.perf_counter();last_done=0
    worker_times=Counter()
    observed=Counter()
    def observe(record):observed.update([record['status']])
    def report(force=False):
        nonlocal last_report,last_done
        now=time.perf_counter();done=counts['filtered']+counts['cache_hits']+counts['metadata_only']
        if force or done-last_done>=progress_every or now-last_report>=5:
            elapsed=max(now-started,1e-6)
            eta=(len(selected)-done)/(done/elapsed) if done else 0
            progress(f'Qualitätsprüfung {done}/{len(selected)} | neu: {counts["filtered"]} '
                     f'({counts["filtered"]/elapsed:.1f} Bilder/s) | Cache: {counts["cache_hits"]} '
                     f'| Review bisher: {observed["review"]} '
                     f'| ETA ca. {eta/60:.1f} min')
            last_report,last_done=now,done
    def consume():
        nonlocal dirty
        relative,future=pending.popleft()
        result=future.result();record=result['record']
        record.update(id=signature(relative)[:24],relative_path=relative)
        record.pop('landmarks',None)
        observe(record)
        counts[result['kind']]+=1
        if result['kind']=='filtered' and record.get('size') is None:counts['errors']+=1
        worker_times.update(result.get('timing',{}))
        db.execute('INSERT OR REPLACE INTO images VALUES (?,?)',(relative,json.dumps(record,ensure_ascii=False,allow_nan=False)))
        dirty+=1
        if dirty>=checkpoint_every:
            db.commit();counts['database_commits']+=1;dirty=0
        report()
    try:
        for path in selected:
            relative = path.relative_to(root).as_posix()
            stat = path.stat()
            previous = db.execute('SELECT record FROM images WHERE path=?',(relative,)).fetchone()
            previous = json.loads(previous[0]) if previous else None
            same_config = previous and previous.get('filter_version')==version and not rebuild
            if same_config and previous.get('bytes')==stat.st_size and previous.get('mtime_ns')==stat.st_mtime_ns:
                counts['cache_hits']+=1
                observe(previous)
            else:
                if fleet is None:fleet=WorkerFleet(runtime['workers'],config,version,semantic_weights,detector)
                pending.append((relative,fleet.submit(path,previous if same_config else None)))
            while pending and (len(pending)>=batch_size or pending[0][1].done()):consume()
            report()
        while pending:consume()
        if dirty:db.commit();counts['database_commits']+=1;dirty=0
        finished=True
        report(force=True)
        progress('Filterlisten, Zusammenfassung und kleine Kontaktbögen speichern …')
        records=[]
        for (encoded,) in db.execute('SELECT record FROM images ORDER BY path'):
            record=json.loads(encoded)
            if record['relative_path'] not in all_rel:continue
            if record.get('filter_version')!=version:
                # A limited run after a filter change must not publish old
                # decisions as if they were produced by the new configuration.
                record.update(automatic_status_previous=record['status'],status='review',
                    preferences=[*record.get('preferences',[]),'filter_config_outdated'])
            # Historical rows may still contain raw 478-point detections; do
            # not load them into the published manifest at FFHQ scale.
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
        seconds=time.perf_counter()-started
        counts.update(seconds=seconds,filtered_per_second=counts['filtered']/max(seconds,1e-6),
                      worker_seconds=dict(worker_times),
                      statuses=dict(Counter(r['status'] for r in records)),
                      review_reasons=dict(Counter(reason for r in records if r['status']=='review'
                                                for reason in r.get('reasons',[])+r.get('preferences',[]))),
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
    except Exception as error:
        # Keep the diagnostic on the persistent output volume even if the
        # snapshot-local worker logs disappear with the Colab VM.
        try:
            (output/'runs').mkdir(exist_ok=True)
            atomic_json(output/'runs'/('failure-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')+'.json'),
                dict(status='interrupted',error=str(error),filter_version=version,statistics=counts,
                     resume='Same data root and output; completed decisions stay cached.'))
        except OSError:pass  # Diagnostic I/O must not mask the original failure.
        raise
    finally:
        try:
            if fleet:fleet.close(force=not finished)
        finally:
            # Ctrl+C/model failure keeps all results already handled by this
            # writer. A hard kernel kill may repeat the last unfinished batch.
            try:db.commit()
            finally:db.close()
