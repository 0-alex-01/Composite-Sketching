"""Persistent Drive originals with an incremental, expendable local image copy."""
import hashlib
import json
import os
from pathlib import Path
import shutil

EXTENSIONS = {'.png','.jpg','.jpeg','.webp','.bmp','.tif','.tiff'}


def image_files(root):
    root = Path(root).resolve()
    return sorted(path for path in root.rglob('*') if path.is_file() and not path.is_symlink()
                  and path.suffix.lower() in EXTENSIONS and path.resolve().is_relative_to(root))


def stage_images(source, destination, *, reserve_bytes=2*1024**3, progress=print):
    """Copy every image; preserve timestamps for downstream incremental filtering.

    Stale files are removed only from this owned temporary copy. Source files are
    never written or deleted. Failed copies are retried on the next invocation.
    """
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if source == destination or source.is_relative_to(destination) or destination.is_relative_to(source):
        raise ValueError('Originalbestand und temporäre Kopie müssen getrennte Ordner sein.')
    if not source.is_dir():raise ValueError(f'Bildordner fehlt: {source}')
    files = image_files(source)
    if not files:raise ValueError(f'Keine Bilder in {source}; FFHQ-Teilordner hier ablegen.')
    destination.mkdir(parents=True,exist_ok=True)
    inventory = destination/'.source.json'
    if any(destination.iterdir()) and not inventory.exists():
        raise ValueError('Temporärer Zielordner ist nicht leer und gehört nicht zu diesem Import.')
    previous = json.loads(inventory.read_text()) if inventory.exists() else dict(source=str(source),files={})
    if previous['source'] != str(source):raise ValueError('Temporäre Kopie gehört zu einem anderen Originalbestand.')
    rows = {path.relative_to(source).as_posix():dict(bytes=path.stat().st_size,mtime_ns=path.stat().st_mtime_ns) for path in files}
    def pending(name,row):
        target=destination/name
        return previous['files'].get(name)!=row or not target.is_file() or target.stat().st_size!=row['bytes'] or target.stat().st_mtime_ns!=row['mtime_ns']
    changes = {name:row for name,row in rows.items() if pending(name,row)}
    required = sum(row['bytes'] for row in changes.values())
    if shutil.disk_usage(destination).free < required+reserve_bytes:
        raise ValueError(f'Zu wenig lokale Platte: {required/1024**3:.2f} GiB für Bilder plus Reserve benötigt. STAGE_IMAGES=False nutzt Drive direkt.')
    # Establish ownership before copying so interrupted first runs can resume.
    def save():
        temporary=inventory.with_suffix('.tmp');temporary.write_text(json.dumps(previous));temporary.replace(inventory)
    save()
    for index,(name,row) in enumerate(changes.items(),1):
        origin, target = source/name, destination/name
        target.parent.mkdir(parents=True,exist_ok=True)
        temporary=target.with_name(target.name+'.copying')
        shutil.copyfile(origin,temporary)
        stat=origin.stat()
        if stat.st_size!=row['bytes'] or stat.st_mtime_ns!=row['mtime_ns']:
            temporary.unlink();raise ValueError(f'Original während des Kopierens geändert: {name}; erneut ausführen.')
        os.utime(temporary,ns=(stat.st_atime_ns,row['mtime_ns']))
        temporary.replace(target)
        previous['files'][name]=row
        if index%100==0 or index==len(changes):save()
        if index==1 or index%100==0 or index==len(changes):progress(f'Bildkopie {index}/{len(changes)} neu/geändert ({len(rows)} insgesamt)')
    removed=0
    for name in set(previous['files'])-set(rows):
        target=(destination/name).resolve()
        if target.is_relative_to(destination) and target.is_file():target.unlink();removed+=1
    previous['files']=rows;save()
    result=dict(discovered=len(rows),copied=len(changes),reused=len(rows)-len(changes),removed_local=removed,
                bytes=sum(row['bytes'] for row in rows.values()),source=str(source),root=str(destination))
    progress(json.dumps(result,ensure_ascii=False))
    return result


def staging_root(source, base='/content/composite-images'):
    return Path(base)/hashlib.sha256(str(Path(source).resolve()).encode()).hexdigest()[:16]
