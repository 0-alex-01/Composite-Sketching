"""Frozen common inputs, isolated image-model runs and a shared picture table."""
from datetime import datetime,timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import shutil
import time
import traceback

import numpy as np
from PIL import Image,ImageOps

from evaluation.scripts.method_comparison import common_mask,METHODS
from evaluation.scripts.method_models import MethodModel,PROFILES,supported

ROOT=Path(__file__).resolve().parents[2]
CONFIG=ROOT/'evaluation/configs/methods_three_prompts.json'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=str),encoding='utf-8');temporary.replace(path)


def load_experiment(experiment):
    root=Path(experiment)
    if not (root/'shared/manifest.json').is_file():
        raise FileNotFoundError('Gemeinsame Vergleichseingaben fehlen. Zuerst eines der einzelnen Modellnotebooks mit diesen Versuchspfaden ausführen: '+str(root))
    manifest=json.loads((root/'shared/manifest.json').read_text(encoding='utf-8'))
    identity={k:v for k,v in manifest.items() if k!='experiment_sha256'}
    if digest(identity)!=manifest['experiment_sha256']:raise ValueError('Versuchsmanifest verändert.')
    for relative,expected in manifest['files'].items():
        path=(root/'shared'/relative).resolve()
        if not path.is_relative_to((root/'shared').resolve()) or sha(path)!=expected:
            raise ValueError('Gemeinsame Eingabe verändert: '+relative)
    return manifest


def prepare_experiment(experiment,image_paths,*,protocol=None,detector=None,mask_builder=None,allow_download=False):
    root=Path(experiment);paths=[Path(p) for p in image_paths]
    protocol=json.loads(CONFIG.read_text(encoding='utf-8')) if protocol is None else protocol
    if len(paths)!=3 or len({p.stem for p in paths})!=3:raise ValueError('Genau drei Bilder mit unterschiedlichen Dateinamen wählen.')
    if len(protocol['prompts'])!=3 or len({p['id'] for p in protocol['prompts']})!=3:raise ValueError('Genau drei eindeutige Prompts erforderlich.')
    requested=[dict(id=p.stem,source_sha256=sha(p)) for p in paths]
    if (root/'shared/manifest.json').is_file():
        existing=load_experiment(root)
        if existing['protocol']!=protocol or existing['images']!=requested:
            raise ValueError('Andere Bilder/Prompts im vorhandenen Versuch. Einen neuen EXPERIMENT_NAME wählen.')
        return existing
    if detector is None:
        from src.appearance.masks import detect_landmarks
        detector=detect_landmarks
    mask_builder=common_mask if mask_builder is None else mask_builder
    folder=root/'shared';folder.mkdir(parents=True,exist_ok=True);files={}
    for source,entry in zip(paths,requested):
        image_id=entry['id'];target=folder/image_id;target.mkdir(exist_ok=True)
        with Image.open(source) as opened:image=ImageOps.exif_transpose(opened).convert('RGB')
        if image.width!=image.height:raise ValueError('Quadratische ausgerichtete Porträts wählen: '+str(source))
        size=protocol['resolution'];image=image.resize((size,size),Image.Resampling.LANCZOS)
        image.save(target/'original.png')
        points=np.asarray(detector(image)['pixel_xy'],dtype=float)
        if points.shape!=(478,2) or not np.isfinite(points).all():raise ValueError('Ungültige Gesichtslandmarken.')
        save(target/'landmarks.json',points.tolist())
        for prompt in protocol['prompts']:
            mask=mask_builder(image,points,prompt['task'],allow_download)
            if mask.mode!='L' or mask.size!=image.size or not mask.getbbox():raise ValueError('Ungültige gemeinsame Vergleichsmaske.')
            if protocol.get('mask_feather_px',0):
                from src.appearance.masks import feather_inside
                mask=feather_inside(mask,protocol['mask_feather_px'])
            mask.save(target/(prompt['id']+'-mask.png'))
        for path in target.iterdir():
            if path.is_file():files[path.relative_to(folder).as_posix()]=sha(path)
    manifest=dict(version='method-images-v1',protocol=protocol,images=requested,files=files)
    manifest['experiment_sha256']=digest(manifest);save(folder/'manifest.json',manifest)
    return manifest


def environment():
    values=dict(python=platform.python_version(),packages={})
    for name in ('torch','diffusers','transformers','accelerate','bitsandbytes','mediapipe','numpy'):
        try:values['packages'][name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:pass
    try:
        import torch
        if torch.cuda.is_available():
            free,total=torch.cuda.mem_get_info()
            values.update(gpu=torch.cuda.get_device_name(0),gpu_free_bytes=free,gpu_total_bytes=total,cuda=torch.version.cuda)
    except ImportError:pass
    return values


def run_model(experiment,profile,*,allow_download=False,maskgan_checkpoint=None,flux_quantization='nf4',revision=None,sdxl_cpu_offload=False,source_sha256=None,factory=None):
    if profile not in PROFILES:raise ValueError('Unbekanntes Modellprofil.')
    root=Path(experiment);manifest=load_experiment(root);protocol=manifest['protocol']
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    run=root/'runs'/(profile+'-'+stamp);run.mkdir(parents=True,exist_ok=False)
    shutil.copytree(root/'shared',run/'shared')
    rows=[dict(image=im['id'],prompt_id=p['id'],task=p['task'],method=method,
        status='pending' if supported(method,p['task']) else 'N/A',
        reason='' if supported(method,p['task']) else 'Dieses Verfahren erzeugt keine neuen Bartinhalte.')
        for method in PROFILES[profile] for im in manifest['images'] for p in protocol['prompts']]
    info=dict(version='method-run-v1',profile=profile,created_utc=stamp,experiment_sha256=manifest['experiment_sha256'],
        source_sha256=source_sha256,environment=environment(),status='loading',results=rows,
        settings=dict(flux_quantization=flux_quantization,sdxl_cpu_offload=sdxl_cpu_offload,seed=protocol['seed'],resolution=protocol['resolution']))
    save(run/'run.json',info);model=None
    try:
        model=(factory or MethodModel)(profile,protocol,allow_download=allow_download,
            maskgan_checkpoint=maskgan_checkpoint,flux_quantization=flux_quantization,revision=revision,sdxl_cpu_offload=sdxl_cpu_offload)
        model.load();info['model_metadata']=model.metadata;info['status']='running';save(run/'run.json',info)
        for row in rows:
            if row['status']=='N/A':continue
            prompt=next(p for p in protocol['prompts'] if p['id']==row['prompt_id'])
            base=run/'shared'/row['image'];out=run/'outputs'/row['image']/row['prompt_id']/row['method'];out.mkdir(parents=True)
            with Image.open(base/'original.png') as opened:image=opened.convert('RGB')
            with Image.open(base/(row['prompt_id']+'-mask.png')) as opened:mask=opened.convert('L')
            points=np.asarray(json.loads((base/'landmarks.json').read_text(encoding='utf-8')))
            started=time.perf_counter()
            try:
                result,details=model.render(row['method'],image,points,mask,prompt,protocol['seed'],out)
                if not isinstance(result,Image.Image) or result.size!=image.size:raise ValueError('Unerwartete Ergebnisgröße.')
                result=result.convert('RGB');result.save(out/'result.png')
                difference=np.abs(np.asarray(result).astype(float)-np.asarray(image).astype(float));inside=np.asarray(mask)>0
                row.update(status='executed',seconds=time.perf_counter()-started,details=details,
                    result=(out/'result.png').relative_to(run).as_posix(),result_sha256=sha(out/'result.png'),
                    inside_mae=float(difference[inside].mean()),outside_mae=float(difference[~inside].mean()) if (~inside).any() else None)
            except Exception as error:
                row.update(status='failed',reason=str(error),traceback=traceback.format_exc())
                save(run/'run.json',info)
                if 'out of memory' in str(error).lower():raise
            save(run/'run.json',info);print(row['image'],row['prompt_id'],row['method'],row['status'],flush=True)
        info['status']='completed' if all(r['status'] in ('executed','N/A') for r in rows) else 'completed_with_failures'
    except Exception as error:
        info.update(status='failed',error=str(error),traceback=traceback.format_exc())
        for row in rows:
            if row['status']=='pending':row.update(status='not_run',reason='Modelllauf abgebrochen: '+str(error))
        print(profile,'abgebrochen:',error,flush=True)
    finally:
        if model is not None:
            try:model.close()
            except Exception as error:info['cleanup_error']=str(error)
        save(run/'run.json',info)
    archive=Path(shutil.make_archive(str(run),'zip',root_dir=run))
    return dict(run=run,archive=archive,status=info['status'])


def collect(experiment,*,runs=None):
    from evaluation.scripts.method_table import export_table
    root=Path(experiment);manifest=load_experiment(root);chosen={}
    paths=[Path(p) for p in runs] if runs is not None else sorted((root/'runs').glob('*'))
    for path in paths:
        if not path.is_dir() or not (path/'run.json').is_file():continue
        info=json.loads((path/'run.json').read_text(encoding='utf-8'))
        if info['experiment_sha256']!=manifest['experiment_sha256']:raise ValueError('Ergebnisse gehören zu anderen Bildern/Prompts: '+str(path))
        if info['profile'] not in PROFILES:raise ValueError('Unbekanntes gespeichertes Modellprofil.')
        if info['profile'] in chosen and runs is not None:raise ValueError('Nur einen Lauf je Modellprofil auswählen.')
        previous=chosen.get(info['profile'])
        if previous is None or info['created_utc']>previous[1]['created_utc']:chosen[info['profile']]=(path,info)
    hashes={info.get('source_sha256') for _,info in chosen.values()}
    if len(hashes)>1:raise ValueError('Unterschiedliche Quellversionen: Modelle mit denselben Notebookfassungen ausführen.')
    for path,info in chosen.values():
        frozen=load_experiment(path)
        if frozen['experiment_sha256']!=manifest['experiment_sha256']:raise ValueError('Veränderte eingefrorene Vergleichseingaben.')
        expected={(im['id'],p['id'],m) for m in PROFILES[info['profile']] for im in manifest['images'] for p in manifest['protocol']['prompts']}
        keys=[(r['image'],r['prompt_id'],r['method']) for r in info['results']]
        if len(keys)!=len(set(keys)) or set(keys)!=expected:raise ValueError('Fehlende oder doppelte Ergebniszellen.')
        for row in info['results']:
            if row['status']=='executed':
                result=(path/row['result']).resolve()
                if not result.is_relative_to(path.resolve()) or sha(result)!=row['result_sha256']:
                    raise ValueError('Ergebnisbild verändert oder außerhalb des Laufordners.')
    return export_table(root,manifest,chosen)
