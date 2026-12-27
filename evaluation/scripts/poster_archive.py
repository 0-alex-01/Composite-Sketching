"""Portable ZIP exports from Drive; Google document references are not files."""
from pathlib import Path,PurePosixPath
from zipfile import ZipFile,ZIP_DEFLATED
import json
from evaluation.scripts.poster_csv import read_csv_table

GOOGLE_REFERENCES={'.gsheet','.gdoc','.gslides','.gdraw','.gform','.gsite','.gshortcut'}


def make_review_archive(source,destination,*,progress=print):
    source=Path(source).resolve()
    if not (source/'tasks.json').is_file():raise ValueError('Bewertungsaufgaben fehlen. Zuerst Treffer erzeugen.')
    tasks=json.loads((source/'tasks.json').read_text(encoding='utf-8')).get('tasks',[])
    if not tasks:raise ValueError('Keine Bewertungsbilder vorhanden. Modellstatus in last-run-status.json prüfen; kein leeres ZIP herunterladen.')
    for task in tasks:
        image=(source/task['image']).resolve()
        if not image.is_relative_to(source) or not image.is_file() or image.stat().st_size==0:
            raise ValueError('Bewertungsbild fehlt/ist leer: '+task['image']+'. Treffer-Export vervollständigen.')
    if not (source/'annotations.csv').is_file():raise ValueError('annotations.csv fehlt. Google-Tabelle zuerst als CSV exportieren.')
    try:rows,_=read_csv_table(source/'annotations.csv',required=('task_id',))
    except ValueError as error:raise ValueError('Bewertungszeilen fehlen oder CSV-Spalten ungültig: '+str(error)) from error
    ids={row['task_id'] for row in rows}
    if not {t['task_id'] for t in tasks}<=ids:raise ValueError('Bewertungszeilen fehlen in annotations.csv; kein unvollständiges Bewertungspaket exportieren.')
    return make_archive(source,destination,required=('annotations.csv','tasks.json'),progress=progress)


def make_archive(source,destination,*,required=(),extra_files=(),progress=print):
    source=Path(source).resolve();destination=Path(destination).resolve()
    if not source.is_dir():raise ValueError('Exportordner fehlt: '+str(source))
    if destination.is_relative_to(source):raise ValueError('ZIP außerhalb des exportierten Ordners speichern.')
    for name in required:
        path=(source/name).resolve()
        if not path.is_relative_to(source) or not path.is_file():
            raise ValueError(f'Exportdatei fehlt: {name}. Bei Bearbeitung in Google Tabellen zuerst als CSV exportieren und am ursprünglichen CSV-Pfad speichern.')
    destination.parent.mkdir(parents=True,exist_ok=True)
    temporary=destination.with_suffix(destination.suffix+'.tmp');skipped=[];names=set()
    try:
        with ZipFile(temporary,'w',compression=ZIP_DEFLATED) as archive:
            for path in sorted(source.rglob('*')):
                # Check before opening/stat: Drive may list native documents
                # while rejecting ordinary binary reads with errno 95.
                if path.suffix.lower() in GOOGLE_REFERENCES:
                    skipped.append(path.relative_to(source).as_posix());continue
                if path.is_symlink():raise ValueError('Verknüpfung im Exportordner prüfen: '+str(path))
                if path.is_file():
                    name=path.relative_to(source).as_posix();archive.write(path,name);names.add(name)
            for path,name in extra_files:
                relative=PurePosixPath(name)
                if relative.is_absolute() or '..' in relative.parts or name in names:raise ValueError('Ungültiger/doppelter ZIP-Pfad: '+name)
                archive.write(Path(path),name);names.add(name)
        temporary.replace(destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise  # Never silently skip an unreadable CSV, image or other real file.
    if skipped:progress('Google-Dokumentverweise ausgelassen (Originale bleiben erhalten): '+', '.join(skipped))
    return str(destination)
