"""Freeze a fully checked FFHQ folder or the entire accepted collection."""
from collections import Counter
from contextlib import closing
from copy import deepcopy
import csv
import json
from pathlib import Path
import sqlite3

from src.data_pipeline.embeddings import bound_path
from src.data_pipeline.execution import image_paths
from src.data_pipeline.prepare import atomic_json
from src.face_retrieval.dataset import EXTENSIONS,signature


def _read_sources(source,prefer_checkpoint=False):
    source=Path(source)
    published=source/'manifest.json' if source.is_dir() else source
    database=published.with_name('manifest.sqlite')
    if published.is_file() and not prefer_checkpoint:
        value=json.loads(published.read_text(encoding='utf-8'))
        return value['root'],value['images'],value.get('filter_version'),'manifest.json',published
    if not database.is_file():raise ValueError('Weder Filtermanifest noch SQLite-Zwischenstand vorhanden: '+str(source))
    # A read-only transaction gives a consistent snapshot while a different
    # process continues importing. No writes or changes to the filtering cache.
    with closing(sqlite3.connect(database.resolve().as_uri()+'?mode=ro',uri=True,timeout=30)) as db:
        db.execute('BEGIN')
        root=db.execute("SELECT value FROM meta WHERE key='root'").fetchone()
        if not root:raise ValueError('Datenroot fehlt im Filtercache.')
        rows=[]
        for (encoded,) in db.execute('SELECT record FROM images ORDER BY path'):
            row=json.loads(encoded);row.pop('landmarks',None);rows.append(row)
    overrides=published.with_name('overrides.csv')
    if overrides.exists():
        with overrides.open(encoding='utf-8-sig',newline='') as stream:
            decisions={row['id']:row for row in csv.DictReader(stream)}
        for row in rows:
            if row['id'] in decisions:
                decision=decisions[row['id']]
                if decision['status'] not in ('accepted','review','rejected'):raise ValueError('Ungültiger manueller Status.')
                row.update(automatic_status=row['status'],status=decision['status'],manual_reason=decision.get('reason',''))
    # Match the importer's deterministic content deduplication at this snapshot.
    hashes={}
    for row in rows:
        if row['sha256'] in hashes:row.update(status='rejected',duplicate_of=hashes[row['sha256']])
        elif row['status']!='rejected':hashes[row['sha256']]=row['id']
    return root[0],rows,None,'SQLite checkpoint; overrides + snapshot deduplication',database


def freeze_gallery(source,output,*,data_root=None,batch='auto',prefer_checkpoint=False,
                   expected_count=None,expected_source_count=None):
    for name,value in [('expected_count',expected_count),('expected_source_count',expected_source_count)]:
        if value is not None and (type(value) is not int or value<5):raise ValueError(name+' muss mindestens 5 oder None sein.')
    def check_counts(value):
        if expected_count is not None and value['count']!=expected_count:
            raise ValueError(f'Akzeptierter Bestand: {value["count"]} statt erwarteter {expected_count}. Filtermanifest/Pfade prüfen; keine kleinere Galerie verwenden.')
        if expected_source_count is not None and value['batch_file_count']!=expected_source_count:
            raise ValueError(f'Ausgangsbestand: {value["batch_file_count"]} statt erwarteter {expected_source_count}. Bildroot/Filtervollständigkeit prüfen.')
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    frozen=output/'manifest.json'
    if frozen.exists():
        value=json.loads(frozen.read_text(encoding='utf-8'))
        if batch!='auto' and value['batch']!=batch:raise ValueError('Andere Galerie eingefroren; neuen Ausgabeordner verwenden.')
        if data_root and Path(data_root).resolve()!=Path(value['root']).resolve():
            raise ValueError('Die eingefrorene Galerie gehört zu einem anderen Datenroot; bewusst neuen Ausgabeordner wählen.')
        _validate_gallery(value)
        check_counts(value)
        return value
    original_root,rows,version,kind,actual_source=_read_sources(source,prefer_checkpoint)
    root=Path(data_root or original_root).expanduser().resolve()
    if not root.is_dir():raise ValueError('Bildroot fehlt: '+str(root))
    groups={}
    for row in rows:
        relative=Path(row['relative_path'])
        group=relative.parts[0] if len(relative.parts)>1 else '.'
        groups.setdefault(group,[]).append(row)
    candidates=sorted(groups) if batch=='auto' else [batch]
    notes=[]
    for group in candidates:
        folder=root if group=='all' else (root/group).resolve()
        if not folder.is_relative_to(root):raise ValueError('Batchpfad verlässt den Bildroot.')
        if not folder.is_dir():notes.append(dict(batch=group,reason='Ordner fehlt'));continue
        files=image_paths(folder,EXTENSIONS)
        if group=='.':files=[path for path in files if path.parent==root]
        expected={path.relative_to(root).as_posix() for path in files}
        selected={row['relative_path']:deepcopy(row) for row in (rows if group=='all' else groups.get(group,[]))}
        if not expected or not expected<=set(selected):
            notes.append(dict(batch=group,discovered=len(expected),filtered=len(expected & set(selected)),reason='noch nicht vollständig gefiltert'));continue
        records=[selected[name] for name in sorted(expected)]
        versions={row.get('filter_version') for row in records}
        if len(versions)!=1 or None in versions or version is not None and versions!={version}:
            notes.append(dict(batch=group,reason='gemischte oder veraltete Filterversionen'));continue
        try:
            for row in records:
                if 'filter_config_outdated' in row.get('preferences',[]):raise ValueError('veraltete Filterentscheidung')
                bound_path(root,row)
        except (OSError,ValueError) as error:
            notes.append(dict(batch=group,reason=str(error)));continue
        accepted=[row for row in records if row['status']=='accepted' and row.get('size') and not row.get('duplicate_of')]
        if len(accepted)<5:
            notes.append(dict(batch=group,reason='weniger als fünf akzeptierte Bilder'));continue
        accepted.sort(key=lambda row:row['id'])
        value=dict(schema_version=1,root=str(root),batch=group,count=len(accepted),
            batch_file_count=len(expected),batch_statuses=dict(Counter(row['status'] for row in records)),
            source_kind=kind,source_filter=str(actual_source.resolve()),original_filter_root=original_root,
            source_records_sha256=signature(records),filter_version=next(iter(versions)),
            completeness='All image files present in this folder at freeze time have current filter decisions.',
            images=accepted,fingerprint=signature([(row['id'],row['sha256'],row['status']) for row in accepted]),
            skipped_batches=notes)
        _validate_gallery(value)
        check_counts(value)
        atomic_json(frozen,value)
        with (output/'gallery.csv').open('w',encoding='utf-8-sig',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=['id','relative_path','sha256']);writer.writeheader()
            writer.writerows({key:row[key] for key in writer.fieldnames} for row in accepted)
        return value
    if kind=='manifest.json' and actual_source.with_name('manifest.sqlite').is_file():
        return freeze_gallery(source,output,data_root=data_root,batch=batch,prefer_checkpoint=True,
                              expected_count=expected_count,expected_source_count=expected_source_count)
    raise ValueError('Kein vollständig gefilterter Batch mit mindestens fünf akzeptierten Bildern. '+json.dumps(notes,ensure_ascii=False))


def _validate_gallery(value):
    rows=value['images']
    if len(rows)!=value['count'] or len({row['id'] for row in rows})!=len(rows):raise ValueError('Ungültige Galeriezählung/IDs.')
    if any(row['status']!='accepted' for row in rows):raise ValueError('Galerie enthält nicht freigegebene Bilder.')
    if value['fingerprint']!=signature([(row['id'],row['sha256'],row['status']) for row in rows]):
        raise ValueError('Die eingefrorene Galerie wurde verändert.')


def sample_gallery(population,directory,*,size=2000,seed=42,data_root=None):
    """Fixed seeded ordering; smaller samples are prefixes, no prompt-based selection."""
    if type(size) is not int or size<5 or type(seed) is not int:raise ValueError('Stichprobe mindestens 5 Bilder; ganzzahligen Seed verwenden.')
    source=Path(population)/'manifest.json'
    parent=json.loads(source.read_text(encoding='utf-8'));_validate_gallery(parent)
    if size>parent['count']:raise ValueError(f'Stichprobe {size} ist größer als der akzeptierte Bestand {parent["count"]}.')
    ordered=sorted(parent['images'],key=lambda r:(signature([seed,r['id'],r['sha256']]),r['id']))
    selected=sorted((deepcopy(r) for r in ordered[:size]),key=lambda r:r['id'])
    root=Path(data_root or parent['root']).expanduser().resolve()
    sampling=dict(method='SHA256 seeded permutation of accepted IDs/content; prefix selection',size=size,seed=seed,
        population_count=parent['count'],population_fingerprint=parent['fingerprint'])
    value=dict(parent,root=str(root),images=selected,count=size,sampling=sampling,population_manifest=str(source.resolve()),
        fingerprint=signature([(r['id'],r['sha256'],r['status']) for r in selected]))
    directory=Path(directory);frozen=directory/'manifest.json'
    if frozen.exists():
        prior=json.loads(frozen.read_text(encoding='utf-8'));_validate_gallery(prior)
        if prior.get('sampling')!=sampling or prior['fingerprint']!=value['fingerprint'] or Path(prior['root']).resolve()!=root:
            raise ValueError('Andere Stichprobe/Galerie eingefroren; neuen Ausgabeordner verwenden.')
        return prior
    # The full source snapshot is already frozen. Only the selected files need
    # checking now; do not enumerate/read all 70,000 source images again.
    for row in selected:bound_path(root,row)
    directory.mkdir(parents=True,exist_ok=True);_validate_gallery(value)
    atomic_json(frozen,value)
    with (directory/'gallery.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['id','relative_path','sha256']);writer.writeheader()
        writer.writerows({k:r[k] for k in writer.fieldnames} for r in selected)
    return value


def freeze_protocol(directory,prompts,*,language='de',seed=42,top_k=5,guidelines=None):
    if language not in ('de','en') or top_k!=5:raise ValueError('Hauptvergleich verlangt de/en und Top K = 5.')
    if len(prompts['prompts'])!=10 or [row['id'] for row in prompts['prompts']]!=[f'P{i:02}' for i in range(1,11)]:
        raise ValueError('Genau die zehn festgelegten Prompts P01–P10 verwenden.')
    value=dict(protocol='embedding-poster-v1',language=language,seed=seed,top_k=top_k,prompt_spec=prompts,
        queries=[dict(row,search_text=row[language]) for row in prompts['prompts']],
        translation='none; German passed unchanged' if language=='de' else 'fixed human-authored English translation, identical for all models')
    if guidelines is not None:
        if not isinstance(guidelines,str):raise ValueError('Bewertungsrichtlinien als Text angeben.')
        if guidelines.strip():value['rating_guidelines']=guidelines.strip()
    path=Path(directory)/'protocol.json';path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8'))!=value:raise ValueError('Prompts/Kriterien/Experiment geändert; neuen Ausgabeordner verwenden.')
    else:atomic_json(path,value)
    return value
