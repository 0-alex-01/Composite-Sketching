"""Common-gallery CLIP/FaRL/FLIP/SigLIP2 comparison, including explicit variants."""
import argparse
import base64
from copy import deepcopy
from functools import partial
from io import BytesIO
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
from src.data_pipeline.prepare import load_manifest,atomic_json
from src.data_pipeline.embeddings import HFEncoder,SearchIndex,build_index,verified_image
from src.face_retrieval.dataset import signature
from src.face_retrieval.models import load_encoder,normalize
from src.integrated_prototype.model_pool import dispose,reclaim
from evaluation.scripts.retrieval_evaluation import GERMAN,blind_form,rerank

MODELS=('hf-clip','siglip2','clip','farl','flip','flip_itm')


class LegacyEncoder:
    def __init__(self,name,cache,device,allow_download):
        if name in ('flip','flip_itm'):
            from importlib.metadata import version
            if version('transformers')!='4.40.2':
                raise ValueError('FLIP benötigt die isolierte Transformers-4.40.2-Laufzeit. retrieval_legacy_comparison_colab.ipynb verwenden.')
        self.encoder=load_encoder('flip' if name=='flip_itm' else name,cache,device,allow_download=allow_download)
        self.model=self.encoder.model
        self.metadata=dict(self.encoder.metadata,model_id='legacy:'+('flip' if name=='flip_itm' else name))

    def encode_images(self,images):return self.encoder.encode_images(images)
    def encode_text(self,text):return self.encoder.encode_text(text)

    def close(self):
        self.encoder.model=None
        self.model=None


def collection(manifest,scope,size):
    rows=[deepcopy(row) for row in manifest['images'] if row.get('size') and not row.get('duplicate_of')
          and (scope=='unfiltered' or row['status']=='accepted')]
    rows=sorted(rows,key=lambda row:row['id'])[:size] if size else sorted(rows,key=lambda row:row['id'])
    if not rows:raise ValueError('Keine Bilder für '+scope)
    for row in rows:row['status']='accepted'
    return dict(manifest,images=rows,fingerprint=signature([(r['id'],r['sha256']) for r in rows]))


def query_vector(encoder,text,ensemble):
    prompts=[text] if not ensemble else [text,'A portrait photograph. '+text,'Facial appearance: '+text]
    return normalize(np.mean(np.concatenate([encoder.encode_text(prompt) for prompt in prompts]),axis=0,keepdims=True))


def run(prepared,output,models,*,scopes=('accepted',),sizes=(None,),allow_download=False,batch_size=4,device='cuda',geometric_targets=None):
    manifest=load_manifest(prepared)
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    queries=json.loads((ROOT/'src/face_retrieval/queries.json').read_text(encoding='utf-8'))
    for query,german in zip(queries,GERMAN):query['de']=german
    queries.extend([
        dict(id='Q11',text='A man aged about 35, with a long face, short dark brown hair, a broad nose and thin lips.',
             de='Ein ungefähr 35-jähriger Mann mit länglichem Gesicht, kurzen dunkelbraunen Haaren, breiter Nase und dünnen Lippen.',
             attributes=['ungefähr 35 Jahre','längliches Gesicht','kurze dunkelbraune Haare','breite Nase','dünne Lippen']),
        dict(id='Q12',text='A woman with an oval face, dark eyebrows, full lips and long dark hair.',
             de='Eine Frau mit ovalem Gesicht, dunklen Augenbrauen, vollen Lippen und langen dunklen Haaren.',
             attributes=['ovales Gesicht','dunkle Augenbrauen','volle Lippen','lange dunkle Haare'])])
    all_results=[];failures=[];tasks={};key=[]
    targets=geometric_targets or {}
    for name in models:
        encoder=None
        try:
            encoder=HFEncoder(name,device=device,allow_download=allow_download) if name in ('hf-clip','siglip2') else LegacyEncoder(name,output/'legacy-models',device,allow_download)
            for scope in scopes:
                for size in sizes:
                    selected=collection(manifest,scope,size)
                    group=scope+'-'+str(size or 'all')
                    frozen=output/'collections'/group;frozen.mkdir(parents=True,exist_ok=True)
                    # The exact same immutable IDs/SHA are reused by every model.
                    atomic_json(frozen/'manifest.json',selected)
                    index_meta=build_index(frozen,output/'indexes'/group,encoder,batch_size=batch_size)
                    index=SearchIndex(output/'indexes'/group,encoder=encoder)
                    quality={r['id']:r.get('quality',{}) for r in selected['images']}
                    for query in queries:
                        # The translated condition is an authored, fixed German
                        # -> English translation, never a hidden model translator.
                        for language,text in [('en',query['text']),('de',query['de']),('de-translated-en',query['text'])]:
                            for strategy in ('baseline','prompt-ensemble','geometry-rerank'):
                                started=time.perf_counter()
                                vector=query_vector(encoder,text,strategy=='prompt-ensemble')
                                scores=index.vectors@vector[0]
                                order=np.argsort(-scores,kind='stable')[:min(256,len(scores))]
                                rows=[dict(id=index.ids[i],rank=rank+1,score=float(scores[i]),sha256=index.index['images'][i]['sha256']) for rank,i in enumerate(order)]
                                if name=='flip_itm':
                                    for offset in range(0,len(rows),batch_size):
                                        part=rows[offset:offset+batch_size]
                                        images=[verified_image(selected['root'],next(r for r in selected['images'] if r['id']==row['id'])) for row in part]
                                        logits=encoder.encoder.rerank(text,images)
                                        for row,logit in zip(part,logits):row['score']+=float(logit)
                                    rows=[dict(row,rank=i+1) for i,row in enumerate(sorted(rows,key=lambda r:-r['score']))]
                                if strategy=='geometry-rerank':rows=rerank(rows,quality,targets.get(query['id'],{}))
                                rows=rows[:5]
                                result=dict(query_id=query['id'],language=language,model=name,strategy=strategy,collection=group,
                                    collection_fingerprint=selected['fingerprint'],gallery_count=len(selected['images']),results=rows,
                                    seconds=time.perf_counter()-started,index_statistics=index_meta['statistics'],
                                    model_metadata=encoder.metadata,geometric_targets=targets.get(query['id'],{}) if strategy=='geometry-rerank' else None,
                                    translation='fixed human-authored paired query' if language=='de-translated-en' else None)
                                all_results.append(result)
                                tiles=[]
                                for row in rows:
                                    record=next(r for r in selected['images'] if r['id']==row['id'])
                                    picture=verified_image(selected['root'],record);picture.thumbnail((280,280));tiles.append(picture.copy())
                                    stream=BytesIO();picture.save(stream,format='JPEG',quality=90)
                                    task_id=signature([query['id'],language,row['id']])[:24]
                                    tasks[task_id]=dict(id=task_id,text=text,attributes=query['attributes'],image='data:image/jpeg;base64,'+base64.b64encode(stream.getvalue()).decode())
                                    key.append(dict(task_id=task_id,query_id=query['id'],language=language,model=name,strategy=strategy,collection=group,rank=row['rank'],image_id=row['id']))
                                save_grid(tiles,output/'grids'/group/f'{name}-{query["id"]}-{language}-{strategy}',text,name,strategy)
                                # Survives Colab disconnect/interruption between queries.
                                atomic_json(output/'results.json',dict(results=all_results,failures=failures,ranking_metrics=None))
                    index.encoder=None
        except Exception as error:
            failures.append(dict(model=name,error=str(error)))
            print(name,':',error,flush=True)
        finally:
            if isinstance(encoder,LegacyEncoder):encoder.close()
            elif encoder is not None:dispose(encoder)
            encoder=None
            reclaim()
    atomic_json(output/'results.json',dict(results=all_results,failures=failures,ranking_metrics=None,
        reason='Relevanz und Attributurteile müssen manuell ergänzt werden.'))
    atomic_json(output/'blind-key.json',key)
    blind_form(list(tasks.values()),output)
    return dict(searches=len(all_results),failures=failures)


def save_grid(images,path,text,model,strategy):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    path.parent.mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(1,len(images),figsize=(3*len(images),4),squeeze=False,layout='constrained')
    for i,(ax,image) in enumerate(zip(axes[0],images),1):ax.imshow(image);ax.set_title(f'Rang {i}');ax.axis('off')
    import textwrap
    fig.suptitle(model+' · '+strategy+'\n'+textwrap.fill(text,110),fontsize=12)
    for ext in ('.png','.pdf'):fig.savefig(path.with_suffix(ext),dpi=220,bbox_inches='tight')
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared',type=Path,default=ROOT/'.cache/ffhq')
    parser.add_argument('--output',type=Path,default=ROOT/'evaluation/results/retrieval-matrix')
    parser.add_argument('--models',nargs='+',choices=MODELS,default=['hf-clip','siglip2'])
    parser.add_argument('--scopes',nargs='+',choices=['accepted','unfiltered'],default=['accepted'])
    parser.add_argument('--sizes',nargs='+',default=['all'])
    parser.add_argument('--device',default='cuda');parser.add_argument('--batch-size',type=int,default=4)
    parser.add_argument('--allow-model-download',action='store_true');parser.add_argument('--geometric-targets',type=Path)
    args=parser.parse_args()
    print(run(args.prepared,args.output,args.models,scopes=args.scopes,sizes=[None if n=='all' else int(n) for n in args.sizes],
        device=args.device,batch_size=args.batch_size,allow_download=args.allow_model_download,
        geometric_targets=json.loads(args.geometric_targets.read_text(encoding='utf-8')) if args.geometric_targets else None))


if __name__=='__main__':main()
