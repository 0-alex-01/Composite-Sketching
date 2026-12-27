"""Resumable blind review; partial prompts retain explicit uncertainty bounds."""
import csv
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import random
import re
import statistics

from src.data_pipeline.prepare import atomic_json
from evaluation.scripts.poster_csv import read_csv_table

RATINGS={'erfüllt':1.,'teilweise erfüllt':.5,'nicht erfüllt':0.,'nicht beurteilbar':None}
RATING_ALIASES={'2':'erfüllt','1':'teilweise erfüllt','0':'nicht erfüllt','NB':'nicht beurteilbar'}
FIELDS=['task_id','prompt_id','display_order','attribute_id','attribute_label','rating','usable','reason']
UNCERTAIN_VALUES=('unsicher','unklar','vielleicht','nicht sicher','weiss nicht','nicht beurteilbar','nb','unentschieden','jein')


def uncertain_value(value,choices):
    """Recognize explicit uncertainty, without deciding a provisional yes/no."""
    value=' '.join(value.strip().lower().replace('ß','ss').split())
    if re.search(r'\b(?:unsicher|unklar|vielleicht|unentschieden)\b',value):return True
    if value and not value.strip('? '):return True
    if value.endswith('?') and value.rstrip('? ').strip() in choices:return True
    normalized=' '.join(re.sub(r'[/|,;()\[\]?:–—-]+',' ',value).split())
    if normalized in UNCERTAIN_VALUES:return True
    if normalized in ('ja nein','nein ja','eher ja','eher nein'):return True
    return any(normalized in (choice+' '+word,word+' '+choice) for choice in choices for word in UNCERTAIN_VALUES)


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
        previous,_=read_csv_table(path,required=FIELDS)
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
        rating_values=list(RATINGS),rating_aliases=dict(RATING_ALIASES),usable_values=['ja','nein','unsicher'],
        uncertainty_policy='Unsichere und teilweise bewertete Prompts zählen mit. Sichere Ja bilden die Untergrenze; offene Bildurteile zusätzlich die Obergrenze. Keine automatische Ja/Nein- oder NB-Zuordnung.',
        instructions='Jedes Attribut bewerten; brauchbar ja/nein mindestens einmal pro Bild eintragen. Wiederholte Angaben müssen übereinstimmen.',
        definition=protocol['prompt_spec'].get('usable_definition'),
        rating_guidelines=protocol.get('rating_guidelines'),
        visual_gender_note=protocol['prompt_spec'].get('visual_gender_note')))
    atomic_json(private/'blind-key.json',key)
    return tasks,key


def read_annotations(experiment,tasks,*,path=None,return_format=False):
    path=Path(path) if path is not None else Path(experiment)/'blind/annotations.csv'
    if not path.is_file():
        raise FileNotFoundError(f'Bewertungsdatei fehlt: {path}. Google-Tabelle als CSV exportieren und hier speichern oder UPLOAD_ANNOTATIONS=True wählen.')
    expected={(task['task_id'],a['id']):task for task in tasks for a in task['attributes']}
    labels={task['task_id']:dict(attributes={},usable=None,reasons=[]) for task in tasks};seen=set()
    rows,format_info=read_csv_table(path,required=FIELDS)
    for row in rows:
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
        label=labels[row['task_id']]
        rating_uncertain=rating not in RATINGS and uncertain_value(rating,set(RATINGS)|set(RATING_ALIASES))
        usable_uncertain=uncertain_value(usable,{'ja','nein'})
        if rating and rating not in RATINGS and not rating_uncertain:
            raise ValueError(f'Ungültige Bewertung {rating!r} bei {row["prompt_id"]}, Bild {row["display_order"]}, Attribut {row["attribute_id"]}.')
        if usable and usable not in ('ja','nein') and not usable_uncertain:
            raise ValueError(f'Brauchbar muss ja/nein, unsicher oder leer sein; gefunden {usable!r} bei {row["prompt_id"]}, Bild {row["display_order"]}.')
        if rating_uncertain or usable_uncertain:
            for field,unresolved in (('rating',rating_uncertain),('usable',usable_uncertain)):
                if unresolved:
                    label.setdefault('uncertainties',[]).append(dict(task_id=row['task_id'],prompt_id=row['prompt_id'],
                        display_order=task.get('display_order',row['display_order']),attribute_id=row['attribute_id'],
                        attribute_label=row['attribute_label'],field=field,original_value=row[field]))
        if rating and not rating_uncertain:label['attributes'][row['attribute_id']]=rating
        if usable and not usable_uncertain:
            value=usable=='ja'
            if label['usable'] is not None and label['usable']!=value:raise ValueError('Widersprüchliche Brauchbarkeitsbewertung.')
            label['usable']=value
        if row['reason'].strip():label['reasons'].append(row['reason'].strip())
    for label in labels.values():
        # A hesitant entry keeps the image open even when another attribute row
        # repeats a definitive answer. This must not depend on CSV row order.
        if any(item['field']=='usable' for item in label.get('uncertainties',[])):label['usable']=None
    return (labels,format_info) if return_format else labels


def review_progress(results,queries,key,labels,comparison_models,tasks=()):
    """Include reviewed prompts, distinguish completeness from eligibility."""
    if not comparison_models or len(set(comparison_models))!=len(comparison_models):raise ValueError('Vergleichsmodelle explizit und eindeutig angeben.')
    lookup={(q['model'],q['query_id']):q for q in results}
    task_for={(v['prompt_id'],v['image_id']):task_id for task_id,v in key.items()}
    public={task['task_id']:task for task in tasks};progress=[];missing=[]
    for query in queries:
        for model in comparison_models:
            result=lookup.get((model,query['id']));rows=result['rows'] if result else []
            complete_images=reviewed_images=missing_ratings=missing_usable=0
            for row in rows:
                task_id=task_for.get((query['id'],row['image_id']));label=labels.get(task_id,{})
                absent=[a['label'] for a in query['attributes'] if a['id'] not in label.get('attributes',{})]
                no_usable=label.get('usable') is None
                reviewed_images+=int(bool(label.get('attributes') or label.get('uncertainties') or not no_usable))
                missing_ratings+=len(absent);missing_usable+=int(no_usable)
                complete_images+=int(not absent and not no_usable)
                if absent or no_usable:
                    uncertainty=label.get('uncertainties',[])
                    missing.append(dict(model=model,prompt_id=query['id'],task_id=task_id,
                        display_order=public.get(task_id,{}).get('display_order',''),
                        missing_attributes='; '.join(absent),missing_usable=no_usable,
                        uncertain_usable='; '.join(item['original_value'] for item in uncertainty if item['field']=='usable'),
                        uncertain_attributes='; '.join(item['attribute_label']+': '+item['original_value'] for item in uncertainty if item['field']=='rating')))
            complete=len(rows)==5 and complete_images==5
            eligible=len(rows)==5 and reviewed_images>0
            progress.append(dict(model=model,prompt_id=query['id'],complete=complete,eligible=eligible,
                status='vollständig' if complete else 'Suchtreffer fehlen' if len(rows)!=5 else 'Teilbewertung zählt mit' if eligible else 'Noch unbewertet',
                complete_images=complete_images,reviewed_images=reviewed_images,total_images=len(rows),
                missing_ratings=missing_ratings,missing_usable=missing_usable))
    pending={q['id']:[r['model'] for r in progress if r['prompt_id']==q['id'] and not r['eligible']] for q in queries}
    return dict(common_prompts=[q['id'] for q in queries if not pending[q['id']]],pending=pending,
                fully_rated_common_prompts=[q['id'] for q in queries if all(r['complete'] for r in progress if r['prompt_id']==q['id'])],
                progress=progress,missing_reviews=missing)


def calculate_metrics(results,queries,key,labels,comparison_models):
    coverage=review_progress(results,queries,key,labels,comparison_models)
    common=coverage['common_prompts']
    lookup={(q['model'],q['query_id']):q for q in results}
    query_attributes={q['id']:q['attributes'] for q in queries}
    task_for={(v['prompt_id'],v['image_id']):task_id for task_id,v in key.items()}
    summary=[];attributes=[];prompt_metrics=[];success_thresholds=[]
    for model in comparison_models:
        hits=possible_hits=usable_count=unknown_count=uncertain_count=0;attr_values={}
        confirmed_successes={minimum:0 for minimum in (1,2,3)}
        possible_successes={minimum:0 for minimum in (1,2,3)}
        for qid in common:
            query=lookup[(model,qid)];usable=[];uncertain_images=0
            for row in query['rows']:
                label=labels.get(task_for[(qid,row['image_id'])],{});usable.append(label.get('usable'))
                uncertainty=label.get('uncertainties',[])
                uncertain_images+=int(any(item['field']=='usable' for item in uncertainty))
                for attribute in query_attributes[qid]:
                    aid=attribute['id'];values=attr_values.setdefault((qid,aid),dict(values=[],missing=0,uncertain=0))
                    rating=label.get('attributes',{}).get(aid)
                    if rating is not None:values['values'].append(RATINGS[rating])
                    else:
                        values['missing']+=1
                        values['uncertain']+=int(any(item['field']=='rating' and item['attribute_id']==aid for item in uncertainty))
            confirmed=sum(value is True for value in usable);unknown=sum(value is None for value in usable)
            hit=int(confirmed>0);possible_hit=int(confirmed+unknown>0)
            for minimum in confirmed_successes:
                confirmed_successes[minimum]+=int(confirmed>=minimum)
                possible_successes[minimum]+=int(confirmed+unknown>=minimum)
            hits+=hit;possible_hits+=possible_hit;usable_count+=confirmed;unknown_count+=unknown;uncertain_count+=uncertain_images
            prompt_metrics.append(dict(model=model,prompt_id=qid,confirmed_usable=confirmed,
                confirmed_unusable=sum(value is False for value in usable),uncertain_usable=uncertain_images,
                missing_usable=unknown-uncertain_images,hit_at_5=hit,hit_at_5_upper=possible_hit,
                precision_at_5=confirmed/5,precision_at_5_upper=(confirmed+unknown)/5,
                **{f'success_at_5_min_{minimum}':int(confirmed>=minimum) for minimum in (2,3)},
                **{f'success_at_5_min_{minimum}_upper':int(confirmed+unknown>=minimum) for minimum in (2,3)}))
        for minimum in confirmed_successes:
            success_thresholds.append(dict(model=model,min_usable=minimum,top_k=5,prompts=len(common),
                confirmed_successful_prompts=confirmed_successes[minimum] if common else None,
                possible_successful_prompts=possible_successes[minimum] if common else None,
                confirmed_rate=confirmed_successes[minimum]/len(common) if common else None,
                possible_rate=possible_successes[minimum]/len(common) if common else None))
        times=[r['seconds'] for r in results if r['model']==model and (not common or r['query_id'] in common)]
        summary.append(dict(model=model,prompts=len(common),hits=hits if common else None,
            hit_at_5=hits/len(common) if common else None,
            hits_upper=possible_hits if common else None,hit_at_5_upper=possible_hits/len(common) if common else None,
            precision_at_5=usable_count/(5*len(common)) if common else None,
            precision_at_5_upper=(usable_count+unknown_count)/(5*len(common)) if common else None,
            unknown_usable_top5=unknown_count,uncertain_usable_top5=uncertain_count,missing_usable_top5=unknown_count-uncertain_count,
            complete_prompts=sum(r['complete'] for r in coverage['progress'] if r['model']==model and r['prompt_id'] in common),
            **{f'success_at_5_min_{minimum}':confirmed_successes[minimum]/len(common) if common else None for minimum in (2,3)},
            **{f'success_at_5_min_{minimum}_upper':possible_successes[minimum]/len(common) if common else None for minimum in (2,3)},
            usable_top5=usable_count if common else None,median_search_seconds=statistics.median(times) if times else None,
            timing_prompts=len(times),text_encoding_included=True,image_embeddings_precomputed=True,
            itm_image_loading_included=model=='flip_itm'))
        for (qid,aid),entry in attr_values.items():
            values=entry['values'];assessable=[v for v in values if v is not None]
            attributes.append(dict(model=model,prompt_id=qid,attribute_id=aid,
                mean=sum(assessable)/len(assessable) if assessable else None,
                assessable=len(assessable),not_assessable=len(values)-len(assessable),missing=entry['missing'],uncertain=entry['uncertain']))
    return dict(**coverage,models=summary,attributes=attributes,prompt_metrics=prompt_metrics,
        success_thresholds=success_thresholds,total_prompts=len(queries),
        basis='Gemeinsame mindestens teilweise bewertete Prompts aller explizit ausgewählten Modelle mit je fünf gespeicherten Treffern. Unsicherheit und einzelne leere Bildurteile schließen keinen bewerteten Prompt aus; ganz unbewertete Prompts bleiben ausgeschlossen.',
        quality_policy='confirmed_lower_bound_with_upper',
        quality_definition='Hit@5 und Precision@5 zeigen sicher bestätigte Treffer (Untergrenze). *_upper zählt zusätzlich alle offenen Bildurteile als möglicherweise brauchbar. Der Nenner bleibt n Prompts bzw. 5*n Bilder; Unsicherheit wird weder als sichere Ablehnung noch als halber Treffer interpretiert.',
        success_threshold_definition='Erfolgsquote mindestens m von Top 5 = Prompts mit mindestens m sicher brauchbaren Top-5-Bildern / gemeinsame bewertete Prompts, für m=1,2,3. m=1 entspricht Hit@5. Die mögliche Obergrenze zählt offene Bildurteile zusätzlich als möglicherweise brauchbar. Das ist keine Suche nur unter den ersten m Rängen.',
        additional_metrics_note='Die Quoten für mindestens zwei/drei brauchbare Bilder sind eine nachträglich ergänzte explorative Auswertung. Ursprüngliches Hit@5 und Precision@5 bleiben erhalten; alle drei Schwellen werden gemeinsam berichtet.',
        attribute_scale='erfüllt=1, teilweise erfüllt=0.5, nicht erfüllt=0; nicht beurteilbar ausgeschlossen',
        rating_input_aliases=dict(RATING_ALIASES))


def evaluate(experiment,gallery,protocol,results,comparison_models):
    experiment=Path(experiment)
    public=json.loads((experiment/'blind/tasks.json').read_text(encoding='utf-8'))
    key=json.loads((experiment/'private/blind-key.json').read_text(encoding='utf-8'))
    labels,format_info=read_annotations(experiment,public['tasks'],return_format=True)
    uncertain=[item for label in labels.values() for item in label.get('uncertainties',[])]
    metrics=calculate_metrics(results,protocol['queries'],key,labels,comparison_models)
    metrics.update(review_progress(results,protocol['queries'],key,labels,comparison_models,public['tasks']))
    metrics['uncertain_reviews']=uncertain
    metrics['uncertainty_policy']='Unsicherheit schließt den Prompt nicht aus. Hit@5/P@5 zählen sichere Ja als Untergrenze und offene Bildurteile zusätzlich als mögliche Obergrenze. Gemischte Ja/Unsicher-Angaben bleiben unbekannt; unsichere Attribute gehen nicht in das Attributmittel ein.'
    annotation=experiment/'blind/annotations.csv'
    metrics['annotation_source']=dict(path=str(annotation.resolve()),sha256=hashlib.sha256(annotation.read_bytes()).hexdigest(),
        evaluated_at_utc=datetime.now(timezone.utc).isoformat(),
        rated_attributes=sum(len(label['attributes']) for label in labels.values()),
        total_attributes=sum(len(task['attributes']) for task in public['tasks']),
        usable_images=sum(label['usable'] is not None for label in labels.values()),total_images=len(labels),format=format_info,
        uncertain_usable_images=len({item['task_id'] for item in uncertain if item['field']=='usable'}),
        uncertain_attributes=sum(item['field']=='rating' for item in uncertain))
    metrics['gallery_count']=gallery['count'];metrics['gallery_fingerprint']=gallery['fingerprint']
    metrics['gallery_verification']=gallery.get('verification',dict(full_snapshot=True,method='supplied_gallery'))
    if gallery.get('sampling'):metrics['sampling']=gallery['sampling']
    atomic_json(experiment/'metrics.json',metrics)
    for name,rows,empty_fields in [('model-summary',metrics['models'],[]),
            ('attribute-summary',metrics['attributes'],['model','prompt_id','attribute_id','mean','assessable','not_assessable','missing','uncertain']),
            ('prompt-summary',metrics['prompt_metrics'],['model','prompt_id','confirmed_usable','confirmed_unusable','uncertain_usable','missing_usable','hit_at_5','hit_at_5_upper','precision_at_5','precision_at_5_upper','success_at_5_min_2','success_at_5_min_3','success_at_5_min_2_upper','success_at_5_min_3_upper']),
            ('success-thresholds',metrics['success_thresholds'],['model','min_usable','top_k','prompts','confirmed_successful_prompts','possible_successful_prompts','confirmed_rate','possible_rate']),
            ('bewertungsstatus',metrics['progress'],['model','prompt_id','complete','eligible','status','complete_images','reviewed_images','total_images','missing_ratings','missing_usable']),
            ('offene-bewertungen',metrics['missing_reviews'],['model','prompt_id','task_id','display_order','missing_attributes','missing_usable','uncertain_usable','uncertain_attributes']),
            ('unsichere-bewertungen',uncertain,['task_id','prompt_id','display_order','attribute_id','attribute_label','field','original_value'])]:
        with (experiment/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as stream:
            fields=list(rows[0]) if rows else empty_fields
            writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    from evaluation.scripts.poster_figures import LABELS
    with (experiment/'poster-table.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['Modell','Hit@5','Precision@5','Mediane Suchzeit (s)','Ausgewertete Prompts','Status',
            'Hit@5 möglich','Precision@5 möglich','Unsichere Bildurteile','Fehlende Bildurteile',
            'Erfolg ≥2 von 5','Erfolg ≥3 von 5','Erfolg ≥2 von 5 möglich','Erfolg ≥3 von 5 möglich'])
        for row in metrics['models']:
            n=row['prompts'];total=len(protocol['queries'])
            status=(f'{n} von {total} Prompts; {row["complete_prompts"]} vollständig; Hit@5/P@5 sind bestätigte Untergrenzen' if n
                else 'Noch kein gemeinsam bewerteter Prompt; bewertungsstatus.csv prüfen')
            writer.writerow([LABELS.get(row['model'],row['model']),row['hit_at_5'],row['precision_at_5'],row['median_search_seconds'],n,status,
                row['hit_at_5_upper'],row['precision_at_5_upper'],row['uncertain_usable_top5'],row['missing_usable_top5'],
                row['success_at_5_min_2'],row['success_at_5_min_3'],row['success_at_5_min_2_upper'],row['success_at_5_min_3_upper']])
    n=len(metrics['common_prompts'])
    lines=[f'Explorativer Vergleich auf einer Galerie mit {gallery["count"]} Bildern laut gespeicherten Modellläufen und {len(protocol["queries"])} vorgegebenen Suchaufgaben.']
    if gallery.get('verification',{}).get('note'):lines.append('Galerienachweis: '+gallery['verification']['note'])
    if gallery.get('sampling'):
        sampling=gallery['sampling']
        lines.append(f'Feste Stichprobe von {gallery["count"]} aus {sampling["population_count"]} akzeptierten Bildern, Seed {sampling["seed"]}. Die Aussagen beziehen sich auf diese Teilgalerie; keine stratifizierte Stichprobe.')
    source=metrics['annotation_source']
    lines.append(f'Eingelesene CSV: {source["path"]}\nBewertet: {source["rated_attributes"]}/{source["total_attributes"]} Attribute; Brauchbarkeit: {source["usable_images"]}/{source["total_images"]} Bilder.\nVergleichsmodelle: '+', '.join(comparison_models)+'.')
    delimiter='Tabulator' if format_info['delimiter']=='tab' else repr(format_info['delimiter'])
    lines.append(f'Erkanntes Tabellenformat: Trennzeichen {delimiter}, Kodierung {format_info["encoding"]}, {format_info["rows"]} Datenzeilen. Die Quelldatei bleibt unverändert.')
    lines.append(metrics['basis']+'\n'+metrics['quality_definition']+' Das sind Bewertungsgrenzen, keine statistischen Konfidenzintervalle.')
    lines.append(metrics['success_threshold_definition']+'\n'+metrics['additional_metrics_note'])
    if uncertain:
        lines.append(f'Unsichere Angaben: {source["uncertain_usable_images"]} Bild/Prompt-Paare bei usable und {source["uncertain_attributes"]} Attributurteile. Betroffene bewertete Prompts zählen mit. Sichere Ja bilden die Untergrenze; unsichere und leere Bildurteile erweitern die mögliche Obergrenze. Originalwerte und Bildnummern: unsichere-bewertungen.csv; Details je Prompt: prompt-summary.csv.')
    if not n:
        lines.append('Noch keine gemeinsame mindestens teilweise bewertete Aufgabe mit fünf Treffern je Modell. Hit@5 und Precision@5 bleiben offen; es wird keine bewertungsabhängige Grafik erzeugt. Mindestens eine Bewertung (auch unsicher) je ausgewähltem Modell und Prompt reicht. Details: bewertungsstatus.csv und offene-bewertungen.csv.')
        if not source['rated_attributes'] and not source['usable_images'] and not uncertain:lines.append('Die eingelesene CSV enthält noch keine Bewertungen. Änderungen in Google Tabellen aktualisieren die ursprüngliche CSV nicht automatisch: als CSV exportieren und ersetzen oder UPLOAD_ANNOTATIONS=True wählen.')
    absent=sorted(set(comparison_models)-{result['model'] for result in results})
    if absent:lines.append('Keine gespeicherten Suchtreffer für: '+', '.join(absent)+'. EVALUATION_MODELS prüfen; fehlende Modelle werden nicht stillschweigend entfernt.')
    if n:
        lines.append(f'Bewertungsgrundlage: {n} von {len(protocol["queries"])} Prompts, identisch für alle Vergleichsmodelle: '+', '.join(metrics['common_prompts'])+'. Gemeinsam vollständig: '+(', '.join(metrics['fully_rated_common_prompts']) or 'noch keiner')+'.')
        for row in metrics['models']:
            lines.append(f'{row["model"]}: Hit@5 sicher {row["hit_at_5"]:.1%}, möglich bis {row["hit_at_5_upper"]:.1%}; Precision@5 sicher {row["precision_at_5"]:.1%}, möglich bis {row["precision_at_5_upper"]:.1%}. Unsichere Bildurteile: {row["uncertain_usable_top5"]}; leere Bildurteile: {row["missing_usable_top5"]}.')
        for row in metrics['success_thresholds']:
            if row['min_usable']==1:continue
            lines.append(f'{row["model"]}: Mindestens {row["min_usable"]} brauchbare Bilder unter Top 5 bei sicher {row["confirmed_successful_prompts"]}/{n} Prompts ({row["confirmed_rate"]:.1%}), möglich bis {row["possible_successful_prompts"]}/{n} ({row["possible_rate"]:.1%}).')
        best=max(row['hits'] for row in metrics['models']);tied=[r for r in metrics['models'] if r['hits']==best]
        if len(tied)>1:
            lines.append('Gleichstand beim sicher bestätigten Hit@5: '+', '.join(r['model'] for r in tied)+'. Mögliche Obergrenzen, Precision@5 und die separat ausgewiesene Attributpassung ergänzen die Beurteilung.')
            measured=[r for r in tied if r['median_search_seconds'] is not None]
            if len(measured)==len(tied):
                fastest=min(measured,key=lambda r:r['median_search_seconds'])
                lines.append(f'Unter den beim bestätigten Hit@5 gleichauf liegenden Modellen hatte {fastest["model"]} die kürzeste gemessene mediane Suchzeit ({fastest["median_search_seconds"]:.4f} s); offene Urteile können die Qualitätsrangfolge noch ändern.')
    lines.append('Suchzeiten enthalten Text-Encoding und Ranking bei bereits berechneten Bild-Embeddings; FLIP+ITM enthält zusätzlich Bildlesen und Re-Ranking. Modellladen und Indexaufbau sind ausgeschlossen. Rohe Ähnlichkeitsscores sind keine modellübergreifenden Qualitätswerte. Keine Verallgemeinerung über diese zehn explorativen Prompts und diese Galerie hinaus.')
    (experiment/'auswertung.txt').write_text('\n\n'.join(lines)+'\n',encoding='utf-8')
    return metrics
