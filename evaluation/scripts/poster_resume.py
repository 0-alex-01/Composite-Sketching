"""Resume the saved poster evaluation without loading models or original images."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import shutil

from evaluation.scripts.poster_archive import make_archive
from evaluation.scripts.poster_csv import read_csv_table
from evaluation.scripts.poster_recovery import experiment_path,saved_gallery
from evaluation.scripts.poster_retrieval import read_results
from evaluation.scripts.poster_review import FIELDS,evaluate,read_annotations
from evaluation.scripts.poster_figures import hit_chart
from src.data_pipeline.prepare import atomic_json


def load_saved_experiment(output,language='de',*,full_gallery_dir=None):
    experiment,protocol=experiment_path(output,language)
    required=(experiment/'blind/tasks.json',experiment/'private/blind-key.json')
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f'Bewertungszuordnung fehlt: {path}. Den vollständigen gespeicherten Suchversuch oder Ergebnisexport verwenden, einschließlich blind/tasks.json und private/blind-key.json.')
    gallery,gallery_dir=saved_gallery(output,experiment,protocol,full_gallery_dir=full_gallery_dir)
    results,states=read_results(experiment,gallery,verify_membership=gallery['verification']['full_snapshot'])
    tasks={t['task_id']:t for t in json.loads(required[0].read_text(encoding='utf-8'))['tasks']}
    key=json.loads(required[1].read_text(encoding='utf-8'))
    for query in results:
        for row in query['rows']:
            identity=f"{gallery['fingerprint']}|{protocol['language']}|{query['query_id']}|{row['image_id']}"
            task_id=hashlib.sha256(identity.encode()).hexdigest()[:20]
            if task_id not in tasks or key.get(task_id,{}).get('image_id')!=row['image_id'] or key[task_id].get('prompt_id')!=query['query_id'] or tasks[task_id].get('prompt_id')!=query['query_id']:
                raise ValueError('Bewertungsaufgaben und Bildzuordnung passen nicht zu den gespeicherten Modelltreffern: '+query['query_id'])
    atomic_json(experiment/'gallery-status.json',dict(gallery_count=gallery['count'],gallery_fingerprint=gallery['fingerprint'],**gallery['verification']))
    return dict(experiment=experiment,gallery_dir=gallery_dir,gallery=gallery,protocol=protocol,results=results,model_states=states)


def resolve_models(selection,states):
    """The explicit 'saved' policy includes partial runs, never only successes."""
    if selection=='saved':
        models=sorted(states)
        if not models:raise ValueError('Keine gespeicherten Modellläufe. OUTPUT_DIR prüfen oder MODE="generate" wählen.')
        return models
    if not isinstance(selection,(list,tuple)) or not selection or any(not isinstance(m,str) or not m for m in selection) or len(set(selection))!=len(selection):
        raise ValueError('EVALUATION_MODELS="saved" oder eine eindeutige Liste von Modellschlüsseln angeben.')
    return list(selection)


def import_annotations(experiment,source):
    """Validate an exported sheet before replacing the CSV; keep the prior bytes."""
    experiment=Path(experiment);source=Path(source);target=experiment/'blind/annotations.csv'
    tasks=json.loads((experiment/'blind/tasks.json').read_text(encoding='utf-8'))['tasks']
    read_annotations(experiment,tasks,path=source)
    rows,_=read_csv_table(source,required=FIELDS)
    actual={(r['task_id'],r['attribute_id']) for r in rows}
    expected={(task['task_id'],a['id']) for task in tasks for a in task['attributes']}
    if actual!=expected:raise ValueError('CSV enthält nicht alle Bewertungszeilen. Vollständiges Tabellenblatt einschließlich noch leerer Bewertungen exportieren.')
    data=source.read_bytes()
    if target.is_file() and target.read_bytes()==data:return target
    if target.is_file():
        history=experiment/'annotations-history';history.mkdir(exist_ok=True)
        stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        shutil.copyfile(target,history/(stamp+'-annotations.csv'))
    temporary=target.with_suffix('.csv.tmp');temporary.write_bytes(data);temporary.replace(target)
    return target


def evaluate_saved(output,*,language='de',comparison_models='saved',annotations_file=None,full_gallery_dir=None):
    saved=load_saved_experiment(output,language,full_gallery_dir=full_gallery_dir)
    if annotations_file is not None:import_annotations(saved['experiment'],annotations_file)
    models=resolve_models(comparison_models,saved['model_states'])
    metrics=evaluate(saved['experiment'],saved['gallery'],saved['protocol'],saved['results'],models)
    chart=hit_chart(saved['experiment'],metrics)
    return dict(saved,models=models,metrics=metrics,chart=chart)


def make_results_archive(evaluation,destination):
    experiment=evaluation['experiment'];gallery_dir=evaluation['gallery_dir']
    recorded=json.loads((experiment/'metrics.json').read_text(encoding='utf-8'))
    actual=hashlib.sha256((experiment/'blind/annotations.csv').read_bytes()).hexdigest()
    if recorded['annotation_source']['sha256']!=actual:
        raise ValueError('Bewertungen seit der Auswertung geändert. Die gemeinsame Auswertungs-/Exportzelle erneut ausführen.')
    extra_files=[]
    if gallery_dir is not None:
        extra_files=[(gallery_dir/name,'gallery/'+name) for name in ('manifest.json','gallery.csv') if (gallery_dir/name).is_file()]
    return make_archive(experiment,destination,required=(
        'metrics.json','poster-table.csv','prompt-summary.csv','success-thresholds.csv','auswertung.txt','bewertungsstatus.csv','offene-bewertungen.csv','unsichere-bewertungen.csv',
        'protocol.json','blind/annotations.csv','blind/tasks.json','private/blind-key.json','gallery-status.json'),
        extra_files=extra_files)
