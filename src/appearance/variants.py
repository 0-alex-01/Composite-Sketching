"""Three independent seed requests, sequential inference and bounded ZIP exchange."""
import hashlib
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from .packages import load_request


def seeds_for(seed, count=3):
    if type(seed) is not int or not 0<=seed<=2**32-1:raise ValueError('Ungültiger Start-Seed.')
    if type(count) is not int or count not in (3,5):raise ValueError('Drei oder fünf Varianten wählen.')
    return [(seed+i)%2**32 for i in range(count)]


def write_batch(path,requests):
    if len(requests)!=3:raise ValueError('Genau drei Anfragen erwartet.')
    entries={}
    for index,request in enumerate(requests):
        content=Path(request).read_bytes();load_request(BytesIO(content))
        entries[f'request-{index+1}.zip']=content
    manifest=dict(type='appearance-seed-batch-v1',files={name:hashlib.sha256(data).hexdigest() for name,data in entries.items()})
    with ZipFile(path,'w',ZIP_DEFLATED) as archive:
        archive.writestr('batch.json',json.dumps(manifest))
        for name,data in entries.items():archive.writestr(name,data)
    return Path(path)


def read_batch(source):
    with ZipFile(source) as archive:
        names=archive.namelist()
        if len(names)!=4 or len(set(names))!=4 or 'batch.json' not in names:raise ValueError('Drei Pakete und ein Manifest erwartet.')
        if sum(item.file_size for item in archive.infolist())>64_000_000 or archive.getinfo('batch.json').file_size>8000:
            raise ValueError('Variantenpaket zu groß.')
        manifest=json.loads(archive.read('batch.json'))
        expected={'request-1.zip','request-2.zip','request-3.zip'}
        if manifest.get('type')!='appearance-seed-batch-v1' or set(manifest.get('files',{}))!=expected or set(names)!=(expected|{'batch.json'}):
            raise ValueError('Unbekanntes Variantenpaket.')
        requests=[];common=None;seeds=[]
        for name in sorted(expected):
            content=archive.read(name)
            if hashlib.sha256(content).hexdigest()!=manifest['files'][name]:raise ValueError('Verändertes Variantenpaket.')
            _,_,request=load_request(BytesIO(content));seed=request['parameters']['seed'];seeds.append(seed)
            normalized=dict(request,parameters={k:v for k,v in request['parameters'].items() if k!='seed'})
            if common is not None and normalized!=common:raise ValueError('Varianten müssen Bild, Maske, Prompt und übrige Parameter teilen.')
            common=normalized;requests.append((name,content))
        if seeds!=seeds_for(seeds[0]):raise ValueError('Drei aufeinanderfolgende verschiedene Seeds erwartet.')
        return requests


def run_batch(inpainter,source,output,*,progress=None):
    """One model instance, same immutable input, one candidate at a time."""
    requests=read_batch(source)  # Validate ALL candidates before any model load.
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    files={};results=[]
    for index,(name,content) in enumerate(requests):
        path=output/name;path.write_bytes(content)
        if progress:progress(f'Variante {index+1}/3')
        outcome=inpainter.run(path,output/'runs',progress=progress)
        result_name=f'result-{index+1}.zip';files[result_name]=Path(outcome['archive']).read_bytes()
        results.append(dict(file=result_name,seed=load_request(path)[2]['parameters']['seed'],metrics=outcome['metrics']))
    destination=output/'seed-results.zip'
    with ZipFile(destination,'w',ZIP_DEFLATED) as archive:
        archive.writestr('results.json',json.dumps(dict(type='appearance-seed-results-v1',results=results)))
        for name,content in files.items():archive.writestr(name,content)
    return dict(archive=str(destination),results=results)
