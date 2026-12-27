"""Hand-checkable technical test on real images, never poster quality evidence."""
from copy import deepcopy
import csv
import json
from pathlib import Path

import numpy as np
from evaluation.scripts.poster_review import prepare_review,read_annotations,calculate_metrics,FIELDS
from src.data_pipeline.embeddings import verified_image
from src.data_pipeline.prepare import atomic_json


def smoke(gallery,output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    rows=gallery['images'][:6]
    if len(rows)<5:raise ValueError('Mindestens fünf reale Bilder für den Smoke-Test.')
    checked=[]
    for row in rows:
        image=verified_image(gallery['root'],row)
        checked.append(dict(id=row['id'],sha256=row['sha256'],size=list(image.size)))
    # Identity image vectors and fixed text vectors make every rank inspectable.
    vectors=np.eye(len(rows),dtype=np.float32)
    first=np.arange(len(rows),0,-1,dtype=np.float32)
    second=first.copy()
    if len(rows)>5:second=np.roll(first,1)
    order_a=np.argsort(-(vectors@first),kind='stable')[:5]
    order_b=np.argsort(-(vectors@second),kind='stable')[:5]
    queries=[dict(id=qid,de='Technischer Kontrollfall '+qid,search_text='Technischer Kontrollfall '+qid,
        attributes=[dict(id='control',label='Künstliches Kontrollmerkmal')]) for qid in ('P01','P02')]
    protocol=dict(seed=42,language='de',queries=queries,prompt_spec={})
    results=[]
    for model,order in [('CONTROL_A',order_a),('CONTROL_B',order_b)]:
        for query in queries:
            results.append(dict(model=model,query_id=query['id'],seconds=.01,
                rows=[dict(image_id=rows[int(i)]['id'],rank=rank+1) for rank,i in enumerate(order)]))
    tasks,key=prepare_review(output,gallery,protocol,results)
    path=output/'blind/annotations.csv'
    with path.open(encoding='utf-8-sig',newline='') as stream:annotations=list(csv.DictReader(stream))
    for row in annotations:
        identity=key[row['task_id']];index=next(i for i,item in enumerate(rows) if item['id']==identity['image_id'])
        usable=index in (0,1) if row['prompt_id']=='P01' else len(rows)>5 and index==5
        row.update(rating='erfüllt' if usable else 'nicht erfüllt',usable='ja' if usable else 'nein')
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=FIELDS);writer.writeheader();writer.writerows(annotations)
    labels=read_annotations(output,tasks)
    measured=calculate_metrics(results,queries,key,labels,['CONTROL_A','CONTROL_B'])
    expected={'CONTROL_A':(.5,.2),'CONTROL_B':(1.,.2) if len(rows)>5 else (.5,.2)}
    for row in measured['models']:
        hit,precision=expected[row['model']]
        assert row['hit_at_5']==hit and row['precision_at_5']==precision,(row,expected)
    before=path.read_bytes();prepare_review(output,gallery,protocol,results)
    assert path.read_bytes()==before,'Erneuter Lauf verändert Annotationen.'
    missing=deepcopy(labels)
    missing[next(task_id for task_id,entry in key.items() if entry['prompt_id']=='P02')]['usable']=None
    partial=calculate_metrics(results,queries,key,missing,['CONTROL_A','CONTROL_B'])
    assert partial['common_prompts']==['P01','P02'],'Einzelne offene Urteile dürfen den bewerteten Prompt nicht ausschließen.'
    assert partial['fully_rated_common_prompts']==['P01'],'Vollständigkeit muss separat ausgewiesen werden.'
    assert any(r['unknown_usable_top5'] for r in partial['models']),'Offene Bildurteile müssen im Bereich berücksichtigt werden.'
    report=dict(scope='TECHNICAL CONTROL ONLY: real images, synthetic identity vectors and control labels; no pretrained model inference or poster evaluation.',
        checked_real_images=checked,ranking_a=[rows[int(i)]['id'] for i in order_a],ranking_b=[rows[int(i)]['id'] for i in order_b],
        expected_metrics={k:dict(hit_at_5=v[0],precision_at_5=v[1]) for k,v in expected.items()},
        measured=measured,missing_annotation_common_prompts=partial['common_prompts'],preserved_annotations=True,passed=True)
    atomic_json(output/'report.json',report)
    return report
