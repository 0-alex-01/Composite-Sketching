"""Offline-first text/image encoders and content-addressed incremental vectors."""
import json
import hashlib
from io import BytesIO
from pathlib import Path
import sqlite3
import time

import numpy as np
from src.face_retrieval.dataset import read_rgb, signature
from src.face_retrieval.models import normalize
from .prepare import atomic_json, load_manifest

MODEL_IDS = {'hf-clip':'openai/clip-vit-base-patch32', 'siglip2':'google/siglip2-base-patch16-224'}


def bound_path(root,row):
    root=Path(root).resolve();path=(root/row['relative_path']).resolve()
    if not path.is_relative_to(root):raise ValueError('Bildpfad verlässt den Originalbestand.')
    stat=path.stat()
    if stat.st_size!=row['bytes'] or stat.st_mtime_ns!=row.get('mtime_ns'):
        with path.open('rb') as stream:sha=hashlib.file_digest(stream,'sha256').hexdigest()
        if sha!=row['sha256']:raise ValueError('Bild seit Import geändert. Zuerst Qualitätsimport wiederholen: '+row['relative_path'])
    return path


def verified_image(root,row):
    from PIL import Image,ImageOps
    path=bound_path(root,row)
    with path.open('rb') as stream:data=stream.read(40_000_001)
    if len(data)>40_000_000 or hashlib.sha256(data).hexdigest()!=row['sha256']:raise ValueError('Geänderte oder zu große Bilddatei: '+row['relative_path'])
    with Image.open(BytesIO(data)) as opened:return ImageOps.exif_transpose(opened).convert('RGB').copy()


class HFEncoder:
    def __init__(self, name='siglip2', *, device='auto', allow_download=False, model_id=None,revision=None):
        if name not in MODEL_IDS: raise ValueError('Modell muss hf-clip oder siglip2 sein.')
        self.model_id=model_id or MODEL_IDS[name]
        source=self.model_id
        if not allow_download:
            from huggingface_hub import snapshot_download
            try:source=snapshot_download(self.model_id,revision=revision,local_files_only=True)
            except OSError as error:
                raise ValueError(f'Text-Bild-Modell {self.model_id} fehlt im HF-Cache. Kein automatischer Download. '
                                 'Index in Colab erstellen oder Gewichte bewusst bereitstellen.') from error
        from src.integrated_prototype.resources import require_ram
        require_ram(3_200_000_000 if name=='siglip2' else 1_800_000_000,name)
        import torch
        from transformers import AutoModel, AutoProcessor
        if device=='auto': device='cuda' if torch.cuda.is_available() else 'cpu'
        if device.startswith('cuda'):
            if not torch.cuda.is_available():raise ValueError('CUDA ist nicht verfügbar.')
            free,_=torch.cuda.mem_get_info(torch.device(device))
            if free<(2_800_000_000 if name=='siglip2' else 1_200_000_000):raise ValueError('Zu wenig freier VRAM für das Text-Bild-Modell.')
        self.device=device
        # Use the actual HF cache directly; do not make a second repository cache.
        try:
            self.processor=AutoProcessor.from_pretrained(source,revision=revision,local_files_only=not allow_download)
        except OSError as error:
            raise ValueError(f'Text-Bild-Modell {self.model_id} fehlt im HF-Cache. Kein automatischer Download. '
                             'Index in Colab erstellen oder Gewichte bewusst bereitstellen.') from error
        self.model=AutoModel.from_pretrained(source,local_files_only=not allow_download,
                                            revision=revision,torch_dtype=torch.float32).eval().to(device)
        requested_revision=revision
        revision=getattr(self.model.config,'_commit_hash',None)
        if revision is None and not allow_download:revision=Path(source).name
        import re
        if not isinstance(revision,str) or not re.fullmatch('[a-f0-9]{40,64}',revision):
            raise ValueError('Keine eindeutige Modellrevision ermittelt. Es wird kein unversionierter Index erstellt.')
        if requested_revision is not None and revision!=requested_revision:
            raise ValueError('Geladene Modellrevision entspricht nicht dem festgelegten Checkpoint.')
        config={k:v for k,v in self.model.config.to_dict().items() if k not in ('_name_or_path','transformers_version','_commit_hash')}
        tokenizer=self.processor.tokenizer
        from importlib.metadata import version
        self.metadata=dict(model_id=self.model_id,revision=revision,
                           config=config,processor=dict(image=self.processor.image_processor.to_dict(),
                           tokenizer_vocab_sha256=signature(tokenizer.get_vocab()),
                           tokenizer_class=type(tokenizer).__name__,special_tokens=str(tokenizer.special_tokens_map),
                           padding_side=tokenizer.padding_side,truncation_side=tokenizer.truncation_side,
                           model_max_length=tokenizer.model_max_length),
                           adapter_version=2,preprocessing_versions=dict(transformers=version('transformers'),pillow=version('Pillow')),
                           normalization='L2',scoring='cosine',dtype='float32')

    def encode_images(self, images):
        import torch
        inputs=self.processor(images=images,return_tensors='pt').to(self.device)
        with torch.inference_mode():
            output=self.model.get_image_features(**inputs)
            return normalize(output.float().cpu().numpy())

    def encode_text(self, text):
        import torch
        options=dict(padding='max_length',truncation=True) if 'siglip' in self.model_id.lower() else dict(padding=True,truncation=True)
        inputs=self.processor(text=[text],return_tensors='pt',**options).to(self.device)
        with torch.inference_mode():
            return normalize(self.model.get_text_features(**inputs).float().cpu().numpy())


def build_index(prepared, output, encoder, *, batch_size=4, include_review=False, rebuild=False, progress=print):
    if type(batch_size) is not int or not 1<=batch_size<=64: raise ValueError('Batchgröße 1 bis 64 verwenden.')
    manifest=load_manifest(prepared)
    rows=[r for r in manifest['images'] if r['status']=='accepted' or include_review and r['status']=='review']
    if not rows: raise ValueError('Keine akzeptierten Bilder. Kontaktbögen prüfen und overrides.csv pflegen.')
    identity=signature(encoder.metadata)
    output=Path(output)/identity
    output.mkdir(parents=True,exist_ok=True)
    db=sqlite3.connect(output/'vectors.sqlite')
    db.execute('CREATE TABLE IF NOT EXISTS vectors (sha TEXT PRIMARY KEY, dimension INTEGER, vector BLOB)')
    stats=dict(encoded=0,cache_hits=0,model_signature=identity,count=len(rows))
    started=time.perf_counter()
    try:
        missing=[]
        for r in rows:
            bound_path(manifest['root'],r)
            if rebuild or not db.execute('SELECT 1 FROM vectors WHERE sha=?',(r['sha256'],)).fetchone(): missing.append(r)
            else: stats['cache_hits']+=1
        for offset in range(0,len(missing),batch_size):
            batch=missing[offset:offset+batch_size]
            vectors=normalize(encoder.encode_images([verified_image(manifest['root'],r) for r in batch]))
            if vectors.shape[0]!=len(batch): raise ValueError('Encoder lieferte eine falsche Batchgröße.')
            for r,vec in zip(batch,vectors):
                db.execute('INSERT OR REPLACE INTO vectors VALUES (?,?,?)',(r['sha256'],len(vec),np.asarray(vec,dtype='<f4').tobytes()))
            db.commit()
            stats['encoded']+=len(batch);progress(f'Embeddings: {stats["encoded"]}/{len(missing)} neu, {stats["cache_hits"]} im Cache')
        vectors=[]
        for r in rows:
            dimension,blob=db.execute('SELECT dimension,vector FROM vectors WHERE sha=?',(r['sha256'],)).fetchone()
            vec=np.frombuffer(blob,dtype='<f4').copy()
            if len(vec)!=dimension: raise ValueError('Beschädigter Embedding-Cache; --rebuild verwenden.')
            vectors.append(vec)
        vectors=normalize(np.stack(vectors))
        temp=output/'embeddings.tmp.npz'
        np.savez(temp,ids=np.asarray([r['id'] for r in rows]),embeddings=vectors)
        temp.replace(output/'embeddings.npz')
        stats.update(seconds=time.perf_counter()-started,dimension=vectors.shape[1],embedding_bytes=vectors.nbytes)
        with (output/'embeddings.npz').open('rb') as stream:array_sha=hashlib.file_digest(stream,'sha256').hexdigest()
        index=dict(schema_version=1,model=encoder.metadata,model_signature=identity,dataset_fingerprint=manifest['fingerprint'],embeddings_sha256=array_sha,
                   root=manifest['root'],include_review=include_review,images=rows,statistics=stats)
        atomic_json(output/'index.json',index)
        atomic_json(Path(output).parent/'active.json',dict(path=identity))
        progress(json.dumps(stats,ensure_ascii=False))
        return index
    finally: db.close()


class SearchIndex:
    def __init__(self, directory, *, encoder=None):
        directory=Path(directory)
        if (directory/'active.json').exists():
            pointer=Path(json.loads((directory/'active.json').read_text(encoding='utf-8'))['path'])
            directory=pointer if pointer.is_absolute() else directory/pointer
        self.directory=directory
        self.index=json.loads((directory/'index.json').read_text(encoding='utf-8'))
        if self.index.get('embeddings_sha256'):
            with (directory/'embeddings.npz').open('rb') as stream:sha=hashlib.file_digest(stream,'sha256').hexdigest()
            if sha!=self.index['embeddings_sha256']:raise ValueError('Beschädigter Embedding-Index. Neu aufbauen.')
        with np.load(directory/'embeddings.npz',allow_pickle=False) as data:
            self.ids=data['ids'].tolist(); self.vectors=normalize(data['embeddings'])
        if self.ids!=[r['id'] for r in self.index['images']]: raise ValueError('Index und Bildzuordnung sind inkonsistent.')
        if len(self.vectors)!=len(self.ids): raise ValueError('Embeddinganzahl passt nicht zum Manifest.')
        if self.vectors.shape[1]!=self.index['statistics']['dimension']:raise ValueError('Embeddingdimension passt nicht zum Modellindex.')
        self.encoder=encoder

    def search(self, text, *, top_k=5, offset=0, exclude_hashes=()):
        if not isinstance(text,str) or not text.strip() or len(text)>4000: raise ValueError('Beschreibung mit 1 bis 4000 Zeichen angeben.')
        if type(offset) is not int or offset<0 or type(top_k) is not int or not 1<=top_k<=100: raise ValueError('Ungültiger Suchbereich.')
        if self.encoder is None:
            model_id=self.index['model']['model_id']
            name=next((k for k,v in MODEL_IDS.items() if v==model_id),None)
            if name is None: raise ValueError('Encoder dieses Index ist nicht verfügbar.')
            self.encoder=HFEncoder(name)
        if signature(self.encoder.metadata)!=self.index['model_signature']:
            raise ValueError('Textmodell und Bildindex verwenden unterschiedliche Gewichte oder Vorverarbeitung. Index neu aufbauen.')
        started=time.perf_counter()
        query=normalize(self.encoder.encode_text(text))
        if query.shape!=(1,self.vectors.shape[1]): raise ValueError('Text- und Bilddimension passen nicht zusammen.')
        scores=self.vectors@query[0]
        order=[i for i in np.argsort(-scores,kind='stable') if self.index['images'][i]['sha256'] not in exclude_hashes]
        return dict(query=text,seconds=time.perf_counter()-started,total=len(order),offset=offset,
                    model=self.index['model']['model_id'],results=[dict(id=self.ids[i],rank=rank+1+offset,
                    score=float(scores[i]),relative_path=self.index['images'][i]['relative_path'],sha256=self.index['images'][i]['sha256'])
                    for rank,i in enumerate(order[offset:offset+top_k])])

    def path(self, image_id):
        row=next((r for r in self.index['images'] if r['id']==image_id),None)
        if row is None: raise ValueError('Unbekanntes Suchergebnis.')
        root=Path(self.index['root']).resolve(); path=(root/row['relative_path']).resolve()
        if not path.is_relative_to(root): raise ValueError('Ungültiger Bildpfad.')
        return path
