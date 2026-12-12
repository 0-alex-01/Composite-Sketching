"""Bind validated decisions to image-bound annotations, warping and artifacts."""
import json
from pathlib import Path

from PIL import Image, ImageOps

from src.warping.common.artifacts import run_path
from src.warping.common.editor import fingerprint, read_json, save_run
from src.warping.common.deformation import warp_regions
from src.warping.common.model import validate_region
from src.warping.eyes.deformation import warp_eyes
from src.warping.eyes.landmarks import validate_eye
from src.warping.eyes.editor import save_run as save_eye_run

from .catalog import CATALOG, TITLES, parameters, spec_for
from .interpreter import MESSAGES, validate_decision


def load_annotations(image, paths):
    annotations = {}
    for path in paths:
        recipe = read_json(Path(path))
        if recipe.get('schema_version') != 1:
            raise ValueError('Unbekannte Rezeptversion.')
        if recipe.get('image_sha256') != fingerprint(image) or recipe.get('image_size') != list(image.size):
            raise ValueError('Landmarken gehören nicht zu diesem Eingabebild. Original verwenden.')
        feature = 'eyes' if 'eyes' in recipe else recipe.get('feature')
        if feature in annotations:
            raise ValueError('Pro Merkmal nur eine Annotationsdatei übergeben.')
        regions = recipe.get('eyes' if feature == 'eyes' else 'regions')
        spec = None if feature == 'eyes' else spec_for(feature)
        allowed = ('image-left', 'image-right') if feature == 'eyes' else spec.names('all')
        if not isinstance(regions, dict) or not regions or not set(regions) <= set(allowed):
            raise ValueError('Ungültige oder leere Regionsauswahl im Rezept.')
        for region in regions.values():
            if feature == 'eyes':
                validate_eye(region, image.size)
            else:
                validate_region(region, spec, image.size)
        annotations[feature] = regions
    return annotations


def execute(decision, image_path, annotations, *, output=None, text=None, model=None, capture_map=False):
    decision = validate_decision(decision)
    if decision['status'] != 'edit':
        return {'status': decision['status'], 'message': MESSAGES[decision['reason']], 'decision': decision}
    with Image.open(image_path) as opened:
        image = ImageOps.exif_transpose(opened).convert('RGB')
    available = load_annotations(image, annotations)
    instruction = decision['instruction']
    feature = instruction['region']
    if feature not in available:
        raise ValueError(f'Für {TITLES[feature]} fehlen vorbereitete Landmarken (--edit).')
    regions = available[feature]
    selection = instruction['selection']
    # all means both for paired anatomy, never silently edit just one side.
    paired = feature == 'eyes' or spec_for(feature).paired
    names = (['image-left', 'image-right'] if paired else [feature]) if selection == 'all' else [selection]
    if not set(names) <= set(regions):
        raise ValueError('Die gewünschten Bildseiten sind nicht vollständig annotiert.')
    edits = {name: parameters(instruction, regions[name]) for name in names}
    fields = []
    callback = (lambda roi,sx,sy: fields.append((roi,sx,sy))) if capture_map else None
    if feature == 'eyes':
        result, mask, metrics = warp_eyes(image, regions, edits,field_callback=callback)
    else:
        result, mask, metrics = warp_regions(image, regions, edits, spec_for(feature),fit_grid_step=4,field_callback=callback)
    if metrics['changed_pixels'] <= 0 or metrics['motion_scale'] <= 0:
        raise ValueError('Keine wirksame Änderung möglich; es wird kein Ergebnis gespeichert.')
    folder = run_path(output, 'llm-'+feature, Path(image_path))
    op = CATALOG[(feature, instruction['operation'])]
    # Exact natural wording for the acceptance example; generic labels stay accurate
    # even for specialized numeric controls with non-obvious visual semantics.
    intensity = {'small': 'leicht', 'medium': 'mittel', 'strong': 'stark'}[instruction['intensity']]
    verb = 'erhöht' if instruction['direction'] == 'increase' else 'reduziert'
    label = 'Nasenbreite' if (feature, op.name) == ('nose', 'width') else f'{TITLES[feature]} – {op.label}'
    side = '' if not paired else (' (beide Bildseiten)' if selection == 'all' else
                                  ' (bildlinks)' if selection == 'image-left' else ' (bildrechts)')
    article = 'die ' if (feature, op.name) == ('nose', 'width') else 'den Regler '
    message = f'Ich habe {article}{label}{side} {intensity} {verb}.'
    if metrics['motion_scale'] < .999:
        message += f' Die Warping-Begrenzung hat die Stärke auf {metrics["motion_scale"]:.0%} des angeforderten Werts reduziert.'
    if feature == 'eyes':
        save_eye_run(folder, image, Path(image_path), regions, edits, result, mask, metrics, {})
    else:
        save_run(folder, Path(image_path), image, regions, edits, result, mask, metrics, spec_for(feature), {})
    record = {'schema_version': 1, 'text': text, 'model': model, 'decision': decision,
              'resolved_parameters': {n: p.to_dict() for n, p in edits.items()},
              'message': message, 'reference_semantics': 'input_image_neutral_parameters'}
    (folder/'instruction.json').write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    outcome = {'status': 'edited', 'message': message, 'result': str((folder/'result.png').resolve()),
            'folder': str(folder.resolve()), 'decision': decision, 'metrics':metrics}
    if fields:
        import numpy as np
        roi,sx,sy=fields[0]
        path=folder/'inverse-map.npz'
        np.savez_compressed(path,roi=np.asarray(roi),sx=sx,sy=sy)
        outcome['inverse_map']=str(path.resolve())
    return outcome
