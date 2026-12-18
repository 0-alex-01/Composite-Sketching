"""One fixed gallery/text protocol, resumable real-model retrieval and cache reuse."""
from contextlib import closing
from copy import deepcopy
import csv
from datetime import datetime,timezone
import importlib.metadata
import json
import os
from pathlib import Path
import sqlite3
import sys
import time

import numpy as np
from src.data_pipeline.embeddings import build_index,SearchIndex,verified_image
from src.data_pipeline.prepare import atomic_json
from src.face_retrieval.dataset import signature
from src.face_retrieval.models import normalize

ROOT=Path(__file__).resolve().parents[2]


def catalog():return json.loads((ROOT/'evaluation/configs/embedding_poster_models.json').read_text(encoding='utf-8'))


def cache_inventory():
    from huggingface_hub.constants import HF_HUB_CACHE
    from huggingface_hub import scan_cache_dir
    result=dict(hf_hub_cache=str(HF_HUB_CACHE),torch_hub_dir=str(Path(os.environ.get('TORCH_HOME',Path.home()/'.cache/torch'))/'hub'),hf_repositories=[],incomplete=[])
    try:
        info=scan_cache_dir(HF_HUB_CACHE)
        result['hf_repositories']=[dict(repo=repo.repo_id,bytes=repo.size_on_disk,revisions=sorted(r.commit_hash for r in repo.revisions)) for repo in info.repos]
        result['hf_warnings']=[str(warning) for warning in info.warnings]
    except Exception as error:result['hf_scan_note']=str(error)
    if Path(HF_HUB_CACHE).exists():
        result['incomplete']=[dict(path=str(path),bytes=path.stat().st_size) for path in Path(HF_HUB_CACHE).rglob('*.incomplete')]
    if 'torch' in sys.modules:
        result['torch_hub_dir']=sys.modules['torch'].hub.get_dir()
        result['torch_path_source']='torch.hub.get_dir()'
    else:result['torch_path_source']='TORCH_HOME/default; torch not imported for asset discovery'
    result['packages']={}
    for package in ('torch','torchvision','transformers','Pillow','numpy','clip','huggingface-hub'):
        try:result['packages'][package]=importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:result['packages'][package]=None
    result['repository_weight_files']=[]
    for folder in ('checkpoints','weights','models'):
        directory=ROOT/folder
        if directory.exists():
            result['repository_weight_files'].extend(dict(path=str(p),bytes=p.stat().st_size) for p in directory.rglob('*')
                if p.is_file() and p.suffix.lower() in ('.pt','.pth','.bin','.safetensors','.incomplete','.download'))
    return result


def probe_assets(spec,model_cache,inventory):
    key=spec['key'];missing=[];found=[]
    if key in ('clip','farl'):
        filename=spec['checkpoint']
        candidates=[Path(model_cache)/filename,Path.home()/'.cache/clip'/filename,
                    Path(inventory['torch_hub_dir'])/'checkpoints'/filename]
        candidates.extend(Path(item['path']) for item in inventory.get('repository_weight_files',[]) if Path(item['path']).name==filename)
        existing=next((path for path in candidates if path.is_file()),None)
        if existing:found.append(dict(path=str(existing),bytes=existing.stat().st_size))
        else:missing.append(filename)
    else:
        from huggingface_hub import try_to_load_from_cache
        if key in ('flip','flip_itm'):
            repo=spec['source'];revision=spec['revision']
            files=['models/fflip.py','models/mm.py','configs/vision_config.json','configs/bert_config.json','ckpt/FLIP-base.pth']
        else:
            repo=spec['source'];revision=spec.get('revision');files=['config.json','model.safetensors','preprocessor_config.json']
        def cached(filename,repository=repo,commit=revision):
            caches=(None,str(model_cache)) if key in ('flip','flip_itm') and repository==repo else (None,)
            for cache in caches:
                path=try_to_load_from_cache(repository,filename,revision=commit,cache_dir=cache)
                if isinstance(path,str):return path
            return None
        if key not in ('flip','flip_itm'):
            # Support official .bin caches and sharded snapshots without a redundant download.
            weight=cached('model.safetensors') or cached('pytorch_model.bin')
            if not weight:
                index=cached('model.safetensors.index.json') or cached('pytorch_model.bin.index.json')
                if index:
                    files.remove('model.safetensors')
                    files.extend(sorted(set(json.loads(Path(index).read_text())['weight_map'].values())))
                    found.append(dict(path=index,bytes=Path(index).stat().st_size))
            elif weight:
                files.remove('model.safetensors');found.append(dict(path=weight,bytes=Path(weight).stat().st_size))
            tokenizer=cached('tokenizer.json') or cached('spiece.model') or cached('tokenizer.model')
            if tokenizer:found.append(dict(path=tokenizer,bytes=Path(tokenizer).stat().st_size))
            elif key=='hf-clip':files.extend(['vocab.json','merges.txt'])
            else:missing.append(repo+'/tokenizer.json (oder SentencePiece-Datei)')
            optional=cached('tokenizer_config.json')
            if optional:found.append(dict(path=optional,bytes=Path(optional).stat().st_size))
        for filename in files:
            path=cached(filename)
            if isinstance(path,str):found.append(dict(path=path,bytes=Path(path).stat().st_size))
            else:missing.append(repo+'/'+filename)
        if key in ('flip','flip_itm'):
            for filename in ('vocab.txt',):
                path=cached(filename,'bert-base-uncased','86b5e0934494bd15c9632b12f734a8a67f723594')
                if path:found.append(dict(path=path,bytes=Path(path).stat().st_size))
                else:missing.append('bert-base-uncased/'+filename)
    return dict(model=key,checkpoint=spec['checkpoint'],configured_revision=spec.get('revision'),files=found,
                missing=missing,available_bytes=sum(item['bytes'] for item in found))


def load_model(spec,model_cache,device,allow_download):
    from src.integrated_prototype.resources import require_ram
    require_ram(3_200_000_000 if spec['key'] in ('flip','flip_itm','siglip2') else 1_800_000_000,spec['key'])
    if device.startswith('cuda'):
        import torch
        if not torch.cuda.is_available():raise ValueError('CUDA fehlt; GPU-Laufzeit verbinden oder DEVICE bewusst auf cpu setzen.')
        free,_=torch.cuda.mem_get_info(torch.device(device))
        minimum=2_800_000_000 if spec['key'] in ('flip','flip_itm','siglip2') else 1_200_000_000
        if free<minimum:raise ValueError(f'Zu wenig freier VRAM für {spec["key"]}: {free/1e9:.2f} GB; mindestens {minimum/1e9:.1f} GB erforderlich.')
    if spec['key'] in ('hf-clip','siglip2'):
        from src.data_pipeline.embeddings import HFEncoder
        return HFEncoder(spec['key'],model_id=spec['source'],device=device,allow_download=allow_download,revision=spec.get('revision'))
    if spec!=catalog()[spec['key']]:raise ValueError('Legacy-Checkpointkonfiguration weicht vom geprüften Adapter ab.')
    from evaluation.scripts.retrieval_matrix import LegacyEncoder
    # Use an existing repository checkpoint in place; no weight copying.
    if spec['key'] in ('clip','farl'):
        assets=probe_assets(spec,model_cache,cache_inventory())
        if assets['files']:model_cache=Path(assets['files'][0]['path']).parent
    return LegacyEncoder(spec['key'],model_cache,device,allow_download)


def reuse_vectors(gallery,encoder,cache_roots,destination):
    """Import only content-bound vectors with an exact encoder/preprocessing identity."""
    identity=signature(encoder.metadata);target=Path(destination)/identity
    target.mkdir(parents=True,exist_ok=True)
    wanted={row['sha256'] for row in gallery['images']};copied=0;sources=[]
    with closing(sqlite3.connect(target/'vectors.sqlite')) as db:
        db.execute('CREATE TABLE IF NOT EXISTS vectors (sha TEXT PRIMARY KEY, dimension INTEGER, vector BLOB)')
        def import_database(database):
            nonlocal copied
            with closing(sqlite3.connect(database.resolve().as_uri()+'?mode=ro',uri=True)) as old:
                for sha,dimension,blob in old.execute('SELECT sha,dimension,vector FROM vectors'):
                    if sha not in wanted:continue
                    vector=np.frombuffer(blob,dtype='<f4')
                    if vector.size!=dimension or not np.isfinite(vector).all() or np.linalg.norm(vector)<=1e-12:
                        raise ValueError('Beschädigter vorhandener Embedding-Cache: '+str(database))
                    cursor=db.execute('INSERT OR IGNORE INTO vectors VALUES (?,?,?)',(sha,dimension,blob))
                    copied+=cursor.rowcount
        for root in cache_roots:
            root=Path(root)
            if not root.exists():continue
            indexes=[root/'index.json'] if (root/'index.json').is_file() else list(root.rglob('index.json'))
            for path in indexes:
                if path.parent.resolve()==target.resolve():continue
                meta=json.loads(path.read_text(encoding='utf-8'))
                if meta.get('model_signature')!=identity or meta.get('model')!=encoder.metadata:continue
                database=path.with_name('vectors.sqlite')
                if not database.exists():continue
                import_database(database)
                sources.append(str(path))
            # build_index commits image batches before publishing index.json.
            # Its directory is the exact hash of encoder/preprocessing metadata.
            partial=root if root.name==identity else root/identity
            database=partial/'vectors.sqlite'
            if partial.resolve()!=target.resolve() and database.is_file() and not (partial/'index.json').exists():
                import_database(database);sources.append(str(database))
            # Original four-model service: verify the entire original ID/content
            # fingerprint, checkpoint and preprocessing before importing its NPZ.
            for path in root.rglob('manifest.json'):
                arrays=path.with_name('embeddings.npz')
                if not arrays.is_file():continue
                meta=json.loads(path.read_text(encoding='utf-8'));config=meta.get('configuration',{})
                previous=config.get('model',{})
                required={k:v for k,v in encoder.metadata.items() if k!='model_id'}
                if not required or any(previous.get(k)!=v for k,v in required.items()):continue
                from src.face_retrieval.models import sha256_file
                if meta.get('embeddings_sha256')!=sha256_file(arrays):raise ValueError('Beschädigter vorhandener NPZ-Cache: '+str(path))
                with np.load(arrays,allow_pickle=False) as data:
                    ids=data['ids'].tolist();vectors=data['embeddings'].copy()
                lookup={r['id']:r for r in gallery['images']}
                if len(ids)!=len(lookup) or set(ids)!=set(lookup):continue
                records=[{k:lookup[i][k] for k in ('id','relative_path','sha256','size','bytes')} for i in ids]
                if config.get('dataset_fingerprint')!=signature(records):continue
                from importlib.metadata import version
                if any(previous.get(p+'_version')!=version(p) for p in ('Pillow','torchvision') if p+'_version' in previous):continue
                vectors=normalize(vectors)
                if vectors.shape[0]!=len(ids):raise ValueError('Falsche Vektoranzahl im vorhandenen NPZ-Cache.')
                for image_id,vector in zip(ids,vectors):
                    cursor=db.execute('INSERT OR IGNORE INTO vectors VALUES (?,?,?)',
                        (lookup[image_id]['sha256'],len(vector),np.asarray(vector,dtype='<f4').tobytes()))
                    copied+=cursor.rowcount
                sources.append(str(path))
        db.commit()
    return dict(imported_vectors=copied,source_indexes=sources)


def _validate_search(result,gallery,*,verify_membership=True):
    rows=result['rows'];lookup={row['id']:row for row in gallery['images']} if verify_membership else None
    if result['gallery_fingerprint']!=gallery['fingerprint'] or result['gallery_count']!=gallery['count']:
        raise ValueError('Suchlauf verwendet eine andere Galerie.')
    if len(rows)!=5 or [row['rank'] for row in rows]!=[1,2,3,4,5] or len({row['image_id'] for row in rows})!=5:
        raise ValueError('Unvollständige oder doppelte Top-5-Ränge.')
    for row in rows:
        if not isinstance(row.get('image_id'),str) or not row['image_id'] or not isinstance(row.get('sha256'),str) or len(row['sha256'])!=64 or any(c not in '0123456789abcdef' for c in row['sha256']) or not np.isfinite(row['score']):
            raise ValueError('Ungültige Bild-ID, Prüfsumme oder Bewertung im gespeicherten Treffer.')
        if lookup is not None and (row['image_id'] not in lookup or row['sha256']!=lookup[row['image_id']]['sha256']):
            raise ValueError('Treffer gehört nicht zur festgelegten Galerie.')


def run_models(gallery_dir,experiment,checkpoints,*,cache_roots=(),model_cache=None,device='cuda',
               allow_download=False,batch_size=4,factory=None,progress=print):
    gallery=json.loads((Path(gallery_dir)/'manifest.json').read_text(encoding='utf-8'))
    experiment=Path(experiment);experiment.mkdir(parents=True,exist_ok=True)
    protocol=json.loads((experiment/'protocol.json').read_text(encoding='utf-8'))
    inventory=cache_inventory();atomic_json(experiment/'cache-inventory.json',inventory)
    known=catalog();statuses=[]
    if not checkpoints or len({spec['key'] for spec in checkpoints})!=len(checkpoints):raise ValueError('Eindeutige Checkpointliste angeben.')
    model_cache=Path(model_cache or experiment/'model-cache')
    for spec in checkpoints:
        name=spec['key'];folder=experiment/'models'/name;folder.mkdir(parents=True,exist_ok=True)
        path=folder/'results.json';encoder=None
        state=dict(model=name,checkpoint_spec=spec,protocol_sha256=signature(protocol),
                   gallery_fingerprint=gallery['fingerprint'],gallery_count=gallery['count'],queries=[])
        if path.exists():
            prior=json.loads(path.read_text(encoding='utf-8'))
            for field in ('checkpoint_spec','protocol_sha256','gallery_fingerprint','gallery_count'):
                if prior[field]!=state[field]:raise ValueError('Bestehender Versuch unterscheidet sich; anderen Ausgabeordner verwenden: '+name)
            state=prior
            for result in state['queries']:_validate_search(result,gallery)
            if len(state['queries'])==10:
                statuses.append(dict(model=name,status='complete',reused_results=True));continue
        try:
            if name not in known:raise ValueError('Unbekannter Checkpoint: '+name)
            if factory is None:
                assets=probe_assets(spec,model_cache,inventory)
                atomic_json(folder/'assets.json',assets)
                if assets['missing'] and not allow_download:raise ValueError('Lokale Gewichte/Assets fehlen; kein Download: '+', '.join(assets['missing']))
            progress('Modell: '+name)
            encoder=(factory or load_model)(spec,model_cache,device,allow_download)
            if 'model_metadata' in state and state['model_metadata']!=encoder.metadata:
                raise ValueError('Modell/Preprocessing geändert; unvollständigen Versuch nicht mit anderen Gewichten fortsetzen.')
            state['model_metadata']=deepcopy(encoder.metadata)
            # FLIP and FLIP+ITM intentionally share their image vectors.
            shared=experiment/'indexes'
            state['cache_reuse']=reuse_vectors(gallery,encoder,cache_roots,shared)
            index_meta=build_index(gallery_dir,shared,encoder,batch_size=batch_size,progress=progress)
            index=SearchIndex(shared,encoder=encoder)
            if index.ids!=[row['id'] for row in gallery['images']] or len(index.vectors)!=gallery['count']:
                raise ValueError('Modell hat keine Embeddings für die vollständige gemeinsame Galerie.')
            state['index_statistics']=index_meta['statistics']
            atomic_json(path,state)
            completed={row['query_id'] for row in state['queries']}
            for query in protocol['queries']:
                if query['id'] in completed:continue
                started=time.perf_counter();vector=normalize(encoder.encode_text(query['search_text']))
                text_seconds=time.perf_counter()-started
                if vector.shape!=(1,index.vectors.shape[1]):raise ValueError('Text- und Bilddimension passen nicht zusammen.')
                started=time.perf_counter();scores=index.vectors@vector[0]
                order=np.argsort(-scores,kind='stable');rerank_seconds=0.
                if name=='flip_itm':
                    candidates=order[:min(256,len(order))];rescored=np.full(len(scores),-np.inf)
                    rerank_start=time.perf_counter()
                    for offset in range(0,len(candidates),batch_size):
                        positions=candidates[offset:offset+batch_size]
                        images=[verified_image(gallery['root'],gallery['images'][int(i)]) for i in positions]
                        logits=np.asarray(encoder.encoder.rerank(query['search_text'],images))
                        if logits.shape!=(len(positions),) or not np.isfinite(logits).all():raise ValueError('Ungültige ITM-Scores.')
                        rescored[positions]=scores[positions]+logits
                    scores=rescored;order=np.argsort(-scores,kind='stable')
                    rerank_seconds=time.perf_counter()-rerank_start
                ranking_seconds=time.perf_counter()-started
                result=dict(model=name,query_id=query['id'],original_de=query['de'],search_text=query['search_text'],
                    gallery_fingerprint=gallery['fingerprint'],gallery_count=gallery['count'],
                    seconds=text_seconds+ranking_seconds,text_encoding_seconds=text_seconds,
                    ranking_seconds=ranking_seconds,rerank_seconds=rerank_seconds,
                    timing=dict(text_encoding_included=True,image_embedding_build_included=False,
                                itm_image_loading_included=name=='flip_itm'),
                    rows=[dict(image_id=index.ids[int(i)],rank=rank+1,score=float(scores[i]),
                               relative_path=gallery['images'][int(i)]['relative_path'],sha256=gallery['images'][int(i)]['sha256'])
                          for rank,i in enumerate(order[:5])])
                _validate_search(result,gallery);state['queries'].append(result)
                atomic_json(path,state)
            statuses.append(dict(model=name,status='complete',reused_results=False))
        except Exception as error:
            failure=dict(model=name,status='blocked' if not state['queries'] else 'partial',error=str(error),completed_queries=len(state['queries']))
            statuses.append(failure)
            attempts=folder/'attempts';attempts.mkdir(exist_ok=True)
            atomic_json(attempts/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')+'.json'),failure)
            progress(name+': '+str(error))
        finally:
            if encoder is not None:
                if hasattr(encoder,'close'):encoder.close()
                else:
                    encoder.model=None
                del encoder
                import gc;gc.collect()
                if 'torch' in sys.modules and sys.modules['torch'].cuda.is_available():sys.modules['torch'].cuda.empty_cache()
    atomic_json(experiment/'last-run-status.json',dict(models=statuses))
    return statuses


def read_results(experiment,gallery,*,verify_membership=True):
    experiment=Path(experiment);all_queries=[];models={}
    image_records={}
    protocol=json.loads((experiment/'protocol.json').read_text(encoding='utf-8'))
    queries={q['id']:q for q in protocol['queries']}
    for path in sorted((experiment/'models').glob('*/results.json')):
        model=json.loads(path.read_text(encoding='utf-8'));models[model['model']]=model
        if model['protocol_sha256']!=signature(protocol):raise ValueError('Suchlauf stammt aus anderem Textprotokoll.')
        if model['gallery_fingerprint']!=gallery['fingerprint'] or model['gallery_count']!=gallery['count']:
            raise ValueError('Modellläufe verwenden unterschiedliche Galerien.')
        if len({q['query_id'] for q in model['queries']})!=len(model['queries']):raise ValueError('Doppelte Suchaufgabe im Modelllauf.')
        for result in model['queries']:
            _validate_search(result,gallery,verify_membership=verify_membership)
            query=queries.get(result['query_id'])
            if query is None or result['model']!=model['model'] or result['search_text']!=query['search_text'] or result['original_de']!=query['de']:
                raise ValueError('Suchtext/Modell passt nicht zum festgelegten Vergleich.')
            for row in result['rows']:
                identity=(row['sha256'],row['relative_path'])
                if row['image_id'] in image_records and image_records[row['image_id']]!=identity:
                    raise ValueError('Widersprüchliche Bildpfade oder Prüfsummen in gespeicherten Treffern.')
                image_records[row['image_id']]=identity
            all_queries.append(result)
    fields=['model','query_id','original_de','search_text','rank','image_id','relative_path','score','checkpoint','revision','search_seconds']
    with (experiment/'top5.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for query in all_queries:
            metadata=models[query['model']]['model_metadata'];spec=models[query['model']]['checkpoint_spec']
            for row in query['rows']:
                writer.writerow(dict(model=query['model'],query_id=query['query_id'],original_de=query['original_de'],
                    search_text=query['search_text'],rank=row['rank'],image_id=row['image_id'],relative_path=row['relative_path'],score=row['score'],
                    checkpoint=spec['checkpoint'],revision=metadata.get('revision',metadata.get('checkpoint_sha256',spec.get('revision'))),search_seconds=query['seconds']))
    return all_queries,models
