"""Paired retrieval queries and blind attribute forms; metrics require judgments."""
import argparse
import base64
from collections import defaultdict
from io import BytesIO
import json
import math
from pathlib import Path
import random
import sys

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from src.data_pipeline.embeddings import SearchIndex
from src.face_retrieval.dataset import read_rgb,signature

GERMAN=[
 'Eine Person mit ovalem Gesicht, kurzen dunkelbraunen Haaren, dicken Augenbrauen und mittelgroßer Nase.',
 'Eine Person mit rundem Gesicht, vollen Wangen, hellblonden Haaren und dünnen Augenbrauen.',
 'Eine Person mit breiter Nase, weiten Nasenlöchern und runder Nasenspitze.',
 'Eine Person mit schmaler Nase, geradem Nasenrücken und leicht spitzer Nasenspitze.',
 'Eine Person mit mandelförmigen Augen, leicht angehobenen äußeren Augenwinkeln und dicken Augenbrauen.',
 'Eine Person mit runden Augen, großem Augenabstand und eher geraden Augenbrauen.',
 'Eine Person mit vollen Lippen, ausgeprägtem Amorbogen und relativ schmalem Mund.',
 'Eine Person mit dünnen Lippen, breitem Mund und markantem eckigem Kiefer.',
 'Eine Person mit langem schmalem Gesicht, markanten Wangenknochen, tief liegenden Augen, schmaler Nase und dünnen Lippen.',
 'Eine Person mit breitem Gesicht, rundem Kinn, vollen Wangen, breiter Nase, vollen Lippen und dunklen lockigen Haaren.']


def metrics(ranking,judgments,*,gallery_count=None,complete_collection=False,k=5):
    rows=sorted(ranking,key=lambda r:r['rank'])[:k]
    values=[judgments.get(r.get('image_id',r.get('id'))) for r in rows]
    for value in judgments.values():
        if value is not None and (isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not 0<=value<=3):raise ValueError('Relevanz muss 0..3 oder null sein.')
    known=all(v is not None for v in values) and len(rows)==k
    result=dict(precision_at_1=float(values[0]>0) if values and values[0] is not None else None,
                precision_at_5=sum(v>0 for v in values)/k if known else None,
                hit_rate_at_5=bool(any(v is not None and v>0 for v in values)) if known else None,
                ndcg_at_5=None,judged_top_k=sum(v is not None for v in values),requested_k=k)
    if known and complete_collection and gallery_count is not None and len([v for v in judgments.values() if v is not None])==gallery_count:
        ideal=sorted([v for v in judgments.values() if v is not None],reverse=True)[:k]
        dcg=lambda a:sum((2**v-1)/math.log2(i+2) for i,v in enumerate(a))
        result['ndcg_at_5']=dcg(values)/dcg(ideal) if dcg(ideal)>0 else None
    result['policy']='Unbewertet bleibt unbekannt; nDCG nur bei vollständiger Galeriebewertung.'
    return result


def attribute_average(labels):
    mapping={'fulfilled':1.,'partial':.5,'absent':0.,'uncertain':None}
    if any(v not in mapping for v in labels):raise ValueError('Unbekannte Attributbewertung.')
    values=[mapping[v] for v in labels if mapping[v] is not None]
    return dict(mean=sum(values)/len(values) if values else None,judged=len(values),total=len(labels))


def rerank(rows,quality,targets,weight=.2):
    """Exploratory rank fusion; only explicitly supplied normalized ratios count."""
    allowed={'nose_width','mouth_width','face_aspect','eye_spacing','lip_height'}
    if not set(targets)<=allowed or any(v not in ('increase','decrease') for v in targets.values()):raise ValueError('Ungültiges geometrisches Ziel.')
    if not targets:return list(rows)
    rank_score={r['id']:1-(r['rank']-1)/max(1,len(rows)-1) for r in rows}
    geometry=defaultdict(list)
    for feature,direction in targets.items():
        values=sorted((quality[r['id']][feature],r['id']) for r in rows if feature in quality.get(r['id'],{}))
        for i,(_,ident) in enumerate(values):
            percentile=i/max(1,len(values)-1);geometry[ident].append(percentile if direction=='increase' else 1-percentile)
    scored=[dict(r,baseline_rank=r['rank'],fusion_score=(1-weight)*rank_score[r['id']]+weight*sum(geometry[r['id']])/len(geometry[r['id']])
                 if geometry[r['id']] else rank_score[r['id']]) for r in rows]
    return [dict(row,rank=i+1) for i,row in enumerate(sorted(scored,key=lambda r:-r['fusion_score']))]


def blind_form(tasks,output):
    random.Random(42).shuffle(tasks)
    html='''<!doctype html><html lang="de"><meta charset="utf-8"><title>Blinde Attributbewertung</title><style>body{font:18px system-ui;max-width:1000px;margin:40px auto;padding:20px}img{width:240px}article{display:flex;gap:30px;border-top:1px solid #ccc;padding:24px}label{display:block;margin:10px}select,button{padding:10px}button{position:sticky;top:10px}</style><h1>Blinde Attributbewertung</h1><p>Modell und Rang bleiben verborgen. Unbeurteilbare Merkmale bleiben unbekannt. Die Auswahl wird lokal als JSON gespeichert.</p><button id="save">Bewertungen herunterladen</button><main id="tasks"></main><script>const tasks=TASKS;const ratings={};for(const task of tasks){const article=document.createElement('article'),image=document.createElement('img'),form=document.createElement('div'),text=document.createElement('p');image.src=task.image;text.textContent=task.text;form.append(text);for(const attribute of task.attributes){const label=document.createElement('label'),select=document.createElement('select');label.textContent=attribute+' ';for(const [value,title] of [['','Bitte bewerten'],['fulfilled','Erfüllt'],['partial','Teilweise erfüllt'],['absent','Nicht erfüllt'],['uncertain','Nicht beurteilbar']]){const option=document.createElement('option');option.value=value;option.textContent=title;select.append(option)}select.onchange=()=>{ratings[task.id]??={};ratings[task.id][attribute]=select.value};label.append(select);form.append(label)}article.append(image,form);document.getElementById('tasks').append(article)}document.getElementById('save').onclick=()=>{const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify({ratings},null,2)],{type:'application/json'}));a.download='attribute-ratings.json';a.click();URL.revokeObjectURL(a.href)};</script></html>'''
    (output/'blind-rating.html').write_text(html.replace('TASKS',json.dumps(tasks,ensure_ascii=False).replace('</','<\\/')),encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--index',action='append',required=True,type=Path)
    parser.add_argument('--output',type=Path,default=ROOT/'evaluation/results/retrieval');args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    queries=json.loads((ROOT/'src/face_retrieval/queries.json').read_text(encoding='utf-8'))
    for q,german in zip(queries,GERMAN):q['de']=german
    (args.output/'queries.json').write_text(json.dumps(queries,ensure_ascii=False,indent=2),encoding='utf-8')
    collection=None;results=[];tasks={};key=[];failures=[]
    for directory in args.index:
        try:
            index=SearchIndex(directory);identity=sorted((r['id'],r['sha256']) for r in index.index['images'])
            if collection is not None and collection!=identity:raise ValueError('Modellvergleich benötigt exakt denselben Bildbestand.')
            collection=identity
            for query in queries:
                for language,text in [('en',query['text']),('de',query['de'])]:
                    result=index.search(text,top_k=5);result.update(query_id=query['id'],language=language)
                    results.append(result)
                    for row in result['results']:
                        ident=signature([query['id'],language,row['id']])[:24]
                        image=read_rgb(index.path(row['id']));image.thumbnail((260,260));stream=BytesIO();image.save(stream,format='JPEG',quality=90)
                        tasks[ident]=dict(id=ident,text=text,attributes=query['attributes'],image='data:image/jpeg;base64,'+base64.b64encode(stream.getvalue()).decode())
                        key.append(dict(task_id=ident,query_id=query['id'],language=language,model=result['model'],rank=row['rank'],image_id=row['id']))
            index.encoder=None
        except Exception as error:failures.append(dict(index=str(directory),error=str(error)))
    (args.output/'results.json').write_text(json.dumps(dict(results=results,failures=failures,ranking_metrics=None,
        reason='Relevanzbewertungen fehlen; Similarity ist keine Qualitätsmetrik.'),ensure_ascii=False,indent=2),encoding='utf-8')
    (args.output/'blind-key.json').write_text(json.dumps(key,ensure_ascii=False,indent=2),encoding='utf-8')
    blind_form(list(tasks.values()),args.output)
    print(len(results),'Suchläufe;',failures)


if __name__=='__main__':main()
