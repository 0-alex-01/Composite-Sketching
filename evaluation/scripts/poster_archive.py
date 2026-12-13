"""Portable ZIP exports from Drive; Google document references are not files."""
from pathlib import Path,PurePosixPath
from zipfile import ZipFile,ZIP_DEFLATED

GOOGLE_REFERENCES={'.gsheet','.gdoc','.gslides','.gdraw','.gform','.gsite','.gshortcut'}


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
