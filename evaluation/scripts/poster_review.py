"""Resumable, blinded annotation and strict common-prompt metrics."""
import csv
import hashlib
import json
from pathlib import Path
import random
import statistics

from src.data_pipeline.prepare import atomic_json

RATINGS={'erfüllt':1.,'teilweise erfüllt':.5,'nicht erfüllt':0.,'nicht beurteilbar':None}
RATING_ALIASES={'2':'erfüllt','1':'teilweise erfüllt','0':'nicht erfüllt','NB':'nicht beurteilbar'}
FIELDS=['task_id','prompt_id','display_order','attribute_id','attribute_label','rating','usable','reason']


def prepare_review(experiment,gallery,protocol,results):
    experiment=Path(experiment)
    if not any(query.get('rows') for query in results):
        status=experiment/'last-run-status.json';details=[]
        if status.is_file():
            try:
                state=json.loads(status.read_text(encoding='utf-8'))
                details=[f"{m['model']}: {m['status']} – {m.get('error','keine Treffer gespeichert')}" for m in state.get('models',[])]
            except (OSError,ValueError,KeyError):pass
        raise RuntimeError('Keine Suchtreffer vorhanden – noch keine Bewertung möglich. '
            'Es wird kein leeres Bewertungspaket erzeugt. Zuerst Modellfehler beheben und Treffer erzeugen. '
            f'Diagnose: {status}\n'+'\n'.join(details))
    blind=experiment/'blind';blind.mkdir(parents=True,exist_ok=True)
    private=experiment/'private';private.mkdir(exist_ok=True)
    queries={q['id']:q for q in protocol['queries']};union={qid:{} for qid in queries}
    for query in results:
        for row in query['rows']:
            refs=union[query['query_id']].setdefault(row['image_id'],[])
            refs.append(dict(model=query['model'],rank=row['rank']))
    previous_tasks={}
    if (blind/'tasks.json').exists():
        previous_tasks={t['task_id']:t for t in json.loads((blind/'tasks.json').read_text(encoding='utf-8'))['tasks']}
    tasks=[];key={}
    for qid,images in union.items():
        ids=sorted(images);random.Random(str(protocol['seed'])+qid).shuffle(ids)
        for position,image_id in enumerate(ids,1):
            identity=f"{gallery['fingerprint']}|{protocol['language']}|{qid}|{image_id}"
            task_id=hashlib.sha256(identity.encode()).hexdigest()[:20]
            tasks.append(dict(task_id=task_id,prompt_id=qid,display_order=position,
                text=queries[qid]['search_text'],original_de=queries[qid]['de'],
                image='images/'+task_id+'.jpg',attributes=queries[qid]['attributes']))
            key[task_id]=dict(prompt_id=qid,image_id=image_id,references=images[image_id])
    # Additional models append new tasks; existing contact-sheet positions stay fixed.
    for qid in queries:
        group=[t for t in tasks if t['prompt_id']==qid]
        old=sorted((t for t in group if t['task_id'] in previous_tasks),key=lambda t:previous_tasks[t['task_id']]['display_order'])
        new=[t for t in group if t['task_id'] not in previous_tasks]
        for position,task in enumerate(old+new,1):task['display_order']=position
    tasks.sort(key=lambda t:(t['prompt_id'],t['display_order']))
    path=blind/'annotations.csv';previous=[]
    if path.exists():
        with path.open(encoding='utf-8-sig',newline='') as stream:previous=list(csv.DictReader(stream))
        known={(row['task_id'],row['attribute_id']):row for row in previous}
        if len(known)!=len(previous):raise ValueError('Doppelte Bewertungszeilen; Datei bitte prüfen.')
    else:known={}
    rows=[]
    for task in tasks:
        for attribute in task['attributes']:
            row=dict(task_id=task['task_id'],prompt_id=task['prompt_id'],display_order=task['display_order'],
                     attribute_id=attribute['id'],attribute_label=attribute['label'],rating='',usable='',reason='')
            old=known.pop((task['task_id'],attribute['id']),None)
            if old:
                if old['prompt_id']!=row['prompt_id'] or old['attribute_label']!=row['attribute_label']:
                    raise ValueError('Bewertung passt nicht zum festgelegten Protokoll.')
                for field in ('rating','usable','reason'):row[field]=old[field]
            rows.append(row)
    if known:raise ValueError('Bestehende Bewertungen würden entfallen; anderer Ausgabeordner erforderlich.')
    # Do not rewrite an unchanged user file (including its original row ordering).
    if not path.exists() or {(r['task_id'],r['attribute_id']) for r in previous}!={(r['task_id'],r['attribute_id']) for r in rows}:
        temporary=path.with_suffix('.csv.tmp')
        with temporary.open('w',encoding='utf-8-sig',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=FIELDS);writer.writeheader();writer.writerows(rows)
        temporary.replace(path)
    atomic_json(blind/'tasks.json',dict(seed=protocol['seed'],tasks=tasks,
        rating_values=list(RATINGS),rating_aliases=dict(RATING_ALIASES),usable_values=['ja','nein'],
        instructions='Jedes Attribut bewerten; brauchbar ja/nein mindestens einmal pro Bild eintragen. Wiederholte Angaben müssen übereinstimmen.',
        definition=protocol['prompt_spec'].get('usable_definition'),
        rating_guidelines=protocol.get('rating_guidelines'),
        visual_gender_note=protocol['prompt_spec'].get('visual_gender_note')))
    atomic_json(private/'blind-key.json',key)
    return tasks,key


def read_annotations(experiment,tasks):
    path=Path(experiment)/'blind/annotations.csv'
    expected={(task['task_id'],a['id']):task for task in tasks for a in task['attributes']}
    labels={task['task_id']:dict(attributes={},usable=None,reasons=[]) for task in tasks};seen=set()
    with path.open(encoding='utf-8-sig',newline='') as stream:
        for row in csv.DictReader(stream):
            token=(row['task_id'],row['attribute_id'])
            if token not in expected or token in seen:raise ValueError('Unbekannte/doppelte Task-Attribut-Zuordnung: '+str(token))
            seen.add(token);task=expected[token]
            if row['prompt_id']!=task['prompt_id']:raise ValueError('Prompt-ID in Bewertung verändert.')
            attribute=next(a for a in task['attributes'] if a['id']==row['attribute_id'])
            if row['attribute_label']!=attribute['label']:raise ValueError('Attribut-ID und Beschriftung passen nicht zusammen.')
            rating=row['rating'].strip();usable=row['usable'].strip().lower()
            # Normalize only the in-memory labels; preserve the user's CSV.
            # Numeric 1 means partial, not the normalized full-credit score 1.0.
            rating=RATING_ALIASES.get(rating.upper(),rating)
            if rating and rating not in RATINGS:raise ValueError('Ungültige Bewertung: '+rating)
            if usable and usable not in ('ja','nein'):raise ValueError('Brauchbar muss ja/nein oder leer sein.')
            label=labels[row['task_id']]
            if rating:label['attributes'][row['attribute_id']]=rating
            if usable:
                value=usable=='ja'
                if label['usable'] is not None and label['usable']!=value:raise ValueError('Widersprüchliche Brauchbarkeitsbewertung.')
                label['usable']=value
            if row['reason'].strip():label['reasons'].append(row['reason'].strip())
    return labels


def calculate_metrics(results,queries,key,labels,comparison_models):
    if not comparison_models or len(set(comparison_models))!=len(comparison_models):raise ValueError('Vergleichsmodelle explizit und eindeutig angeben.')
    lookup={(q['model'],q['query_id']):q for q in results}
    task_for={(v['prompt_id'],v['image_id']):task_id for task_id,v in key.items()}
    def complete(model,query):
        result=lookup.get((model,query['id']))
        if result is None:return False
        for row in result['rows']:
            label=labels.get(task_for.get((query['id'],row['image_id'])),{})
            if label.get('usable') is None or any(a['id'] not in label.get('attributes',{}) for a in query['attributes']):return False
        return True
    common=[q['id'] for q in queries if all(complete(model,q) for model in comparison_models)]
    pending={q['id']:[model for model in comparison_models if not complete(model,q)] for q in queries}
    summary=[];attributes=[]
    for model in comparison_models:
        hits=usable_count=0;attr_values={}
        for qid in common:
            query=lookup[(model,qid)];usable=[]
            for row in query['rows']:
                label=labels[task_for[(qid,row['image_id'])]];usable.append(label['usable'])
                for aid,rating in label['attributes'].items():attr_values.setdefault((qid,aid),[]).append(RATINGS[rating])
            hits+=int(any(usable));usable_count+=sum(usable)
        times=[r['seconds'] for r in results if r['model']==model and (not common or r['query_id'] in common)]
        summary.append(dict(model=model,prompts=len(common),hits=hits if common else None,
            hit_at_5=hits/len(common) if common else None,
            precision_at_5=usable_count/(5*len(common)) if common else None,
            usable_top5=usable_count if common else None,median_search_seconds=statistics.median(times) if times else None,
            timing_prompts=len(times),text_encoding_included=True,image_embeddings_precomputed=True,
            itm_image_loading_included=model=='flip_itm'))
        for (qid,aid),values in attr_values.items():
            assessable=[v for v in values if v is not None]
            attributes.append(dict(model=model,prompt_id=qid,attribute_id=aid,
                mean=sum(assessable)/len(assessable) if assessable else None,
                assessable=len(assessable),not_assessable=len(values)-len(assessable)))
    return dict(common_prompts=common,pending=pending,models=summary,attributes=attributes,
        basis='Gemeinsame vollständig bewertete Prompts aller explizit ausgewählten Modelle. Nicht beurteilbare Attribute bleiben unbekannt.',
        attribute_scale='erfüllt=1, teilweise erfüllt=0.5, nicht erfüllt=0; nicht beurteilbar ausgeschlossen',
        rating_input_aliases=dict(RATING_ALIASES))


def evaluate(experiment,gallery,protocol,results,comparison_models):
    experiment=Path(experiment)
    public=json.loads((experiment/'blind/tasks.json').read_text(encoding='utf-8'))
    key=json.loads((experiment/'private/blind-key.json').read_text(encoding='utf-8'))
    metrics=calculate_metrics(results,protocol['queries'],key,read_annotations(experiment,public['tasks']),comparison_models)
    metrics['gallery_count']=gallery['count'];metrics['gallery_fingerprint']=gallery['fingerprint']
    if gallery.get('sampling'):metrics['sampling']=gallery['sampling']
    atomic_json(experiment/'metrics.json',metrics)
    for name,rows in [('model-summary',metrics['models']),('attribute-summary',metrics['attributes'])]:
        with (experiment/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as stream:
            fields=list(rows[0]) if rows else ['model','prompt_id','attribute_id','mean','assessable','not_assessable']
            writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    from evaluation.scripts.poster_figures import LABELS
    with (experiment/'poster-table.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['Modell','Hit@5','Precision@5','Mediane Suchzeit (s)'])
        for row in metrics['models']:
            writer.writerow([LABELS.get(row['model'],row['model']),row['hit_at_5'],row['precision_at_5'],row['median_search_seconds']])
    n=len(metrics['common_prompts']);lines=[f'Explorativer Vergleich auf einer eingefrorenen Galerie mit {gallery["count"]} Bildern und zehn vorgegebenen Suchaufgaben.']
    if gallery.get('sampling'):
        sampling=gallery['sampling']
        lines.append(f'Feste Stichprobe von {gallery["count"]} aus {sampling["population_count"]} akzeptierten Bildern, Seed {sampling["seed"]}. Die Aussagen beziehen sich auf diese Teilgalerie; keine stratifizierte Stichprobe.')
    if not n:lines.append('Noch keine gemeinsame vollständig bewertete Aufgabe. Hit@5 und Precision@5 bleiben offen; es wird keine bewertungsabhängige Grafik erzeugt.')
    else:
        lines.append(f'Bewertungsgrundlage: {n} von 10 Prompts, identisch für alle Vergleichsmodelle: '+', '.join(metrics['common_prompts'])+'.')
        for row in metrics['models']:
            lines.append(f'{row["model"]}: Hit@5 {row["hits"]} von {n} ({row["hit_at_5"]:.1%}); Precision@5 {row["precision_at_5"]:.1%}.')
        best=max(row['hits'] for row in metrics['models']);tied=[r for r in metrics['models'] if r['hits']==best]
        if len(tied)>1:
            lines.append('Gleichstand bei Hit@5: '+', '.join(r['model'] for r in tied)+'. Precision@5 und die separat ausgewiesene Attributpassung (insbesondere P03/P04) ergänzen die Beurteilung.')
            measured=[r for r in tied if r['median_search_seconds'] is not None]
            if len(measured)==len(tied):
                fastest=min(measured,key=lambda r:r['median_search_seconds'])
                lines.append(f'Unter den bei Hit@5 gleichauf liegenden Modellen hatte {fastest["model"]} die kürzeste gemessene mediane Suchzeit ({fastest["median_search_seconds"]:.4f} s); dies ist ein Laufzeitargument für den Prototyp, kein zusätzlicher Qualitätsnachweis.')
    lines.append('Suchzeiten enthalten Text-Encoding und Ranking bei bereits berechneten Bild-Embeddings; FLIP+ITM enthält zusätzlich Bildlesen und Re-Ranking. Modellladen und Indexaufbau sind ausgeschlossen. Rohe Ähnlichkeitsscores sind keine modellübergreifenden Qualitätswerte. Keine Verallgemeinerung über diese zehn explorativen Prompts und diese Galerie hinaus.')
    (experiment/'auswertung.txt').write_text('\n\n'.join(lines)+'\n',encoding='utf-8')
    return metrics
