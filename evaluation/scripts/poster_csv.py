"""Read spreadsheet exports without changing the source file or rating values."""
import csv
from io import StringIO
from pathlib import Path


def read_csv_table(path,*,required):
    path=Path(path);data=path.read_bytes()
    if data.startswith(b'PK\x03\x04'):
        raise ValueError('Die Datei ist eine Excel-Arbeitsmappe. Das Bewertungsblatt zuerst als CSV oder TSV exportieren: '+str(path))
    encoding='utf-16' if data.startswith((b'\xff\xfe',b'\xfe\xff')) else 'utf-8-sig'
    try:text=data.decode(encoding)
    except UnicodeDecodeError:
        encoding='cp1252'
        try:text=data.decode(encoding)
        except UnicodeDecodeError as error:raise ValueError('Dateikodierung nicht lesbar; als UTF-8-CSV exportieren: '+str(path)) from error
    text=text.lstrip('\r\n')
    first,_,rest=text.partition('\n')
    declared=first.strip(' \r')
    if declared.lower().startswith('sep=') and declared[4:] in (',',';','\t'):
        text=rest
    required=set(required);candidates=[]
    for delimiter in (',',';','\t'):
        reader=csv.reader(StringIO(text,newline=''),delimiter=delimiter,skipinitialspace=True,strict=True)
        try:header=next(reader,[])
        except csv.Error:continue
        names=[name.replace('\ufeff','').strip().lower() for name in header]
        candidates.append((len(required.intersection(names)),delimiter,names))
    if not candidates:raise ValueError('CSV-Kopfzeile nicht lesbar: '+str(path))
    _,delimiter,names=max(candidates,key=lambda item:item[0])
    missing=required-set(names)
    if missing:
        found=', '.join(repr(name) for name in names)[:400]
        raise ValueError(f'CSV-Spalten fehlen: {", ".join(sorted(missing))}. Erkannte Kopfzeile: {found}. Komma, Semikolon und Tabulator werden unterstützt. Datei: {path}')
    if len([name for name in names if name])!=len({name for name in names if name}):
        raise ValueError('Doppelte CSV-Spaltennamen in '+str(path))
    reader=csv.reader(StringIO(text,newline=''),delimiter=delimiter,skipinitialspace=True,strict=True)
    next(reader,None);rows=[]
    try:
        for values in reader:
            if not any(value.strip() for value in values):continue
            if len(values)>len(names) and any(value.strip() for value in values[len(names):]):
                raise ValueError(f'Zu viele CSV-Werte in Zeile {reader.line_num}; Texte mit Trennzeichen in Anführungszeichen setzen: {path}')
            # Missing trailing cells remain blank, never a numeric zero or rating.
            values=(values+['']*len(names))[:len(names)]
            if any(value.strip() and not name for name,value in zip(names,values)):
                raise ValueError(f'CSV-Wert ohne Spaltenüberschrift in Zeile {reader.line_num}: {path}')
            rows.append({name:value for name,value in zip(names,values) if name})
    except csv.Error as error:raise ValueError(f'CSV-Formatfehler in Zeile {reader.line_num}: {path}: {error}') from error
    return rows,dict(delimiter='tab' if delimiter=='\t' else delimiter,encoding=encoding,columns=[name for name in names if name],rows=len(rows))
