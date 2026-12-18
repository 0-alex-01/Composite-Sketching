"""Recover saved gallery metadata without regenerating images or model results."""
from copy import deepcopy
import csv
import json
from pathlib import Path

from evaluation.scripts.poster_gallery import _validate_gallery
from src.data_pipeline.prepare import atomic_json
from src.face_retrieval.dataset import signature


def experiment_path(output,language):
    output=Path(output)
    candidates=[output/language,output]
    if output.name=='blind':candidates.append(output.parent)
    for candidate in candidates:
        path=candidate/'protocol.json'
        if path.is_file():
            protocol=json.loads(path.read_text(encoding='utf-8'))
            if protocol['language']!=language:raise ValueError('SEARCH_LANGUAGE passt nicht zum gespeicherten Protokoll.')
            return candidate,protocol
    raise FileNotFoundError(f'Kein gespeicherter Suchversuch unter {output}. Erwartet: {output/language/"protocol.json"}. Den Ordner mit protocol.json, models/ und blind/ wählen. Eine annotations.csv allein enthält noch keine Modelltreffer.')


def _saved_identity(experiment):
    identities=set()
    for path in sorted((experiment/'models').glob('*/results.json')):
        model=json.loads(path.read_text(encoding='utf-8'))
        identities.add((model['gallery_count'],model['gallery_fingerprint']))
    if not identities:raise FileNotFoundError(f'Keine gespeicherten Modelltreffer unter {experiment/"models"}. OUTPUT_DIR prüfen; Bewertungen allein enthalten keine Suchläufe.')
    if len(identities)!=1:raise ValueError('Modellläufe verwenden unterschiedliche Galerien; keine gemeinsame Auswertung möglich.')
    count,fingerprint=identities.pop()
    if type(count) is not int or count<5 or not isinstance(fingerprint,str) or len(fingerprint)!=64 or any(c not in '0123456789abcdef' for c in fingerprint):
        raise ValueError('Ungültige Galeriezählung oder Prüfsumme in gespeicherten Modellläufen.')
    return count,fingerprint


def saved_gallery(output,experiment,protocol,*,full_gallery_dir=None):
    """Use a complete matching snapshot, or explicitly retain only stored identity."""
    output=Path(output);experiment=Path(experiment)
    # Also accept an exported result ZIP, whose gallery/ is beside protocol.json.
    base=experiment.parent if experiment.name==protocol['language'] else experiment
    count,fingerprint=_saved_identity(experiment)
    checked=[]
    def matches(value):return value['count']==count and value['fingerprint']==fingerprint
    def verified(value,source,kind):
        value=deepcopy(value)
        value['verification']=dict(full_snapshot=True,source=str(source),method=kind,
            note='Vollständige Galerie anhand aller IDs und Bildprüfsummen bestätigt.')
        return value
    directories=list(dict.fromkeys((output/'gallery',base/'gallery',experiment/'gallery',base/'evaluation-recovery/gallery')))
    for directory in directories:
        path=directory/'manifest.json'
        if not path.is_file():checked.append(str(path));continue
        value=json.loads(path.read_text(encoding='utf-8'));_validate_gallery(value)
        if not matches(value):raise ValueError('Gespeicherte Galerie passt nicht zu den Modelltreffern: '+str(path))
        return verified(value,path,'saved_manifest'),directory
    for path in dict.fromkeys([d/'gallery.csv' for d in directories]+[base/'gallery.csv']):
        if not path.is_file():continue
        with path.open(encoding='utf-8-sig',newline='') as stream:
            reader=csv.DictReader(stream)
            if not {'id','relative_path','sha256'}<=set(reader.fieldnames or []):continue
            rows=sorted((dict(row,status='accepted') for row in reader),key=lambda row:row['id'])
        value=dict(schema_version=1,count=len(rows),images=rows,
            fingerprint=signature([(r['id'],r['sha256'],r['status']) for r in rows]))
        if matches(value):
            _validate_gallery(value)
            return _store_recovery(base,verified(value,path,'gallery_csv'))
        checked.append(str(path)+' (andere Galerie)')
    population_dirs=[]
    if full_gallery_dir is not None:population_dirs.append(Path(full_gallery_dir))
    population_dirs.append(base.parent/'embedding-poster-accepted-13163/gallery')
    for directory in dict.fromkeys(population_dirs):
        path=directory/'manifest.json'
        if not path.is_file():checked.append(str(path));continue
        try:
            parent=json.loads(path.read_text(encoding='utf-8'));_validate_gallery(parent)
        except (OSError,ValueError,KeyError,TypeError) as error:
            checked.append(str(path)+' (kein gültiger optionaler Galerie-Snapshot: '+str(error)+')')
            continue
        if matches(parent):return verified(parent,path,'matching_population_manifest'),directory
        if parent['count']<count:continue
        seed=protocol['seed']
        ordered=sorted(parent['images'],key=lambda row:(signature([seed,row['id'],row['sha256']]),row['id']))
        rows=sorted((deepcopy(row) for row in ordered[:count]),key=lambda row:row['id'])
        value=dict(parent,images=rows,count=count,
            fingerprint=signature([(r['id'],r['sha256'],r['status']) for r in rows]),
            sampling=dict(method='SHA256 seeded permutation of accepted IDs/content; prefix selection',size=count,seed=seed,
                population_count=parent['count'],population_fingerprint=parent['fingerprint']))
        if matches(value):
            _validate_gallery(value)
            return _store_recovery(base,verified(value,path,'seeded_population_recovery'))
        checked.append(str(path)+' (andere Galerie oder anderer Seed)')
    # Top-5 metrics need the saved rankings and labels, not every gallery image.
    # Do not manufacture a complete manifest from the much smaller result union.
    return dict(count=count,fingerprint=fingerprint,verification=dict(full_snapshot=False,
        source='models/*/results.json',method='saved_result_metadata',checked_paths=checked,
        note='Vollständiger Galerie-Snapshot fehlt. Anzahl und Fingerprint stammen aus den gespeicherten Modellläufen; die Mitgliedschaft aller Galeriebilder ist nicht unabhängig bestätigt.')),None


def _store_recovery(base,gallery):
    directory=base/'evaluation-recovery/gallery';directory.mkdir(parents=True,exist_ok=True)
    atomic_json(directory/'manifest.json',gallery)
    with (directory/'gallery.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['id','relative_path','sha256']);writer.writeheader()
        writer.writerows({k:row[k] for k in writer.fieldnames} for row in gallery['images'])
    return gallery,directory
