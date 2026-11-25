"""Offline instruction translation with grammar-constrained local generation."""
import json
import re
from pathlib import Path

from .catalog import CATALOG, FEATURES, LEVELS, TITLES
from .local_model import DEFAULT_MODEL, load_model
from .rules import prepare_request, clarify, model_text, explicit_direction

REASONS = ('multiple_changes', 'ambiguous', 'unsupported', 'metaphor', 'ambiguous_side', 'no_change')
MESSAGES = {
    'multiple_changes': 'Bitte nenne zunächst eine einzelne Änderung.',
    'ambiguous': 'Was genau soll ich verändern? Bitte nenne Merkmal, Änderung und gegebenenfalls Richtung.',
    'unsupported': 'Diese Änderung wird vom Warping noch nicht unterstützt.',
    'metaphor': 'Bitte beschreibe die gewünschte Form konkret, zum Beispiel „Nase etwas schmaler“.',
    'ambiguous_side': 'Welche Bildseite meinst du: bildlinks oder bildrechts? Bitte schreibe zum Beispiel „Das bildrechte Auge deutlich größer“.',
    'no_change': 'Ich habe nichts verändert.',
}


def enum(values, nullable=False):
    return {'type': ['string', 'null'] if nullable else 'string',
            'enum': [*values, None] if nullable else list(values)}


def object_schema(properties):
    return {'type': 'object', 'properties': properties, 'required': list(properties),
            'additionalProperties': False}


INSTRUCTION_SCHEMA = object_schema({
    'region': enum(FEATURES), 'operation': enum(sorted({n for _, n in CATALOG})),
    'direction': enum(('increase', 'decrease')), 'intensity': enum(LEVELS),
    'reference': enum(('current',)), 'selection': enum(('all', 'image-left', 'image-right')),
})
SCHEMA = object_schema({
    'status': enum(('edit', 'clarify', 'noop')),
    'instruction': {'anyOf': [INSTRUCTION_SCHEMA, {'type': 'null'}]},
    'reason': enum(REASONS, nullable=True),
})

def validate_decision(data):
    if not isinstance(data, dict) or set(data) != {'status', 'instruction', 'reason'}:
        raise ValueError('Ungültiger LLM-Entscheidungsrahmen.')
    status, instruction, reason = data['status'], data['instruction'], data['reason']
    if status in ('clarify', 'noop'):
        allowed = REASONS[:-1] if status == 'clarify' else ('no_change',)
        if instruction is not None or reason not in allowed:
            raise ValueError('Widersprüchliche Rückfrage/Keine-Änderung-Ausgabe.')
        return data
    if status != 'edit' or reason is not None or not isinstance(instruction, dict):
        raise ValueError('Ungültiger Bearbeitungsstatus.')
    if set(instruction) != set(INSTRUCTION_SCHEMA['properties']):
        raise ValueError('Unvollständige oder zusätzliche Bearbeitungsfelder.')
    for key, definition in INSTRUCTION_SCHEMA['properties'].items():
        if not isinstance(instruction[key], str) or instruction[key] not in definition['enum']:
            raise ValueError(f'Ungültiger Wert für {key}.')
    feature = instruction['region']
    if (feature, instruction['operation']) not in CATALOG:
        raise ValueError('Diese Kombination aus Merkmal und Operation existiert nicht.')
    if instruction['selection'] != 'all' and feature not in ('eyes', 'ears', 'eyebrows'):
        raise ValueError('Diese Region unterstützt keine Seitenauswahl.')
    return data


def parse_output(content):
    if not isinstance(content, str) or not content.strip():
        raise ValueError('Lokales Modell lieferte keine vollständige Anweisung; Bild bleibt unverändert.')
    try:
        data = json.loads(content)
    except (ValueError, TypeError) as error:
        raise ValueError('Lokale Modellausgabe ist kein gültiges JSON; Bild bleibt unverändert.') from error
    return validate_decision(data)


EXAMPLES = {
    'nose': [('Nase schmaler', 'width', 'decrease'), ('Nasenspitze anheben', 'tip_lift', 'increase'),
             ('Nasenrücken breiter', 'bridge_width', 'increase')],
    'eyes': [('Augen größer', 'size', 'increase'), ('Augen weiter öffnen', 'opening', 'increase'),
             ('Iris kleiner', 'iris_scale', 'decrease')],
    'face': [('Kinn schmaler', 'chin_width', 'decrease'), ('Kiefer breiter', 'jaw_width', 'increase')],
    'eyebrows': [('Augenbrauen dicker', 'height', 'increase'),
                 ('Augenbrauen dünner', 'height', 'decrease'),
                 ('Inneren Brauenansatz anheben', 'inner_lift', 'increase'),
                 ('Brauenende dicker', 'tail_thickness', 'increase')],
    'cloth': [('Kragen breiter', 'collar_width', 'increase'),
              ('Kleidung breiter', 'width', 'increase'),
              ('Kragenausschnitt tiefer', 'collar_depth', 'increase')],
}


def interpret(text, *, model=None):
    request = prepare_request(text)
    if isinstance(request, dict):
        return validate_decision(request)
    path = Path(model) if model is not None else DEFAULT_MODEL
    engine = load_model(str(path.resolve()))
    operations = {name: op for (feature, name), op in CATALOG.items() if feature == request.region}
    if request.region == 'eyebrows':
        # Whole-brow thickness is height. A partial thickness edit must have an
        # explicitly named inner/tail scope; otherwise it would execute only
        # part of the user's request.
        if not re.search(r'inner|innen|ansatz', request.text, re.IGNORECASE):
            operations.pop('inner_thickness', None)
        if not re.search(r'äußer|außen|ende|spitze|schwanz', request.text, re.IGNORECASE):
            operations.pop('tail_thickness', None)
    if request.region == 'cloth' and re.search(r'kragen', request.text, re.IGNORECASE):
        # Distinguish the neckline from scaling the whole annotated garment.
        operations.pop('width', None)
    if ('size' in operations
            and re.search(r'größer|kleiner|vergrößern|verkleinern', request.text, re.IGNORECASE)
            and not re.search(r'iris|pupille|läppchen|kinn|kiefer|stirn|wange|schläfe|kragen|ansatz|spitze|winkel|lid',
                              request.text, re.IGNORECASE)):
        # Explicit whole-feature size cannot mean spacing or iris size.
        operations = {'size': operations['size']}
    changes = [f'{operation}/{direction}' for operation in operations for direction in ('increase', 'decrease')]
    semantic_schema = object_schema({'change': enum([*changes, 'unclear'])})
    system = (
        'Translate one German face geometry request into a change code. '
        f'The target feature is {request.region} ({TITLES[request.region]}). '
        'Use ONLY the controls below. Return JSON, no explanations. '
        'If the request is unclear or does not describe a supported geometric change, '
        'return {"change":"unclear"}. '
        'Otherwise return {"change":"OPERATION/DIRECTION"}, using a control name and increase or decrease. '
        'increase means increasing the parameter, decrease means decreasing it. '
        'Use specific subpart controls when a subpart is named. '
        'Lifting a tip/corner is *_lift, NOT tilt_deg (whole-feature rotation). '
        'Positive shift_x moves right in the image; positive shift_y moves down. '
        'Positive *_lift moves up. Eye tilt_deg positive lifts outer corners. '
        'Other tilt_deg positive rotates clockwise. '
        'Do not guess an operation for general beauty wishes.\nControls:\n'
        +'\n'.join(f'{name}: {op.label}' for name,op in operations.items()))
    messages = [{'role': 'system', 'content': system}]
    messages.extend([{'role': 'user', 'content': TITLES[request.region]+' schöner machen'},
                     {'role': 'assistant', 'content': '{"change":"unclear"}'}])
    examples = EXAMPLES.get(request.region, []) or [
        (TITLES[request.region]+' '+op.label+' erhöhen', name, 'increase')
        for name,op in list(operations.items())[:2]]
    if not EXAMPLES.get(request.region) and 'width' in operations:
        examples = [*examples, (TITLES[request.region]+' breiter', 'width', 'increase'),
                    (TITLES[request.region]+' schmaler', 'width', 'decrease')]
    for phrase, operation, direction in examples:
        if operation not in operations:
            continue
        messages.extend([{'role': 'user', 'content': phrase},
                         {'role': 'assistant', 'content': json.dumps({'change': operation+'/'+direction})}])
    messages.append({'role': 'user', 'content': model_text(request)})
    result = engine.create_chat_completion(
        messages=messages, response_format={'type': 'json_object', 'schema': semantic_schema},
        temperature=0., max_tokens=64, seed=42)
    choices = result.get('choices', [])
    if len(choices) != 1 or choices[0].get('finish_reason') != 'stop':
        raise ValueError('Lokale Modellausgabe unvollständig; Bild bleibt unverändert.')
    try:
        content = json.loads(choices[0].get('message', {}).get('content'))
    except (ValueError, TypeError) as error:
        raise ValueError('Lokale Modellausgabe ist kein gültiges JSON; Bild bleibt unverändert.') from error
    if not isinstance(content, dict) or set(content) != {'change'} or not isinstance(content['change'], str):
        raise ValueError('Ungültige lokale Übersetzung.')
    if content['change'] == 'unclear':
        return clarify()
    if content['change'] not in changes:
        raise ValueError('Unbekannter lokaler Änderungscode.')
    operation, direction = content['change'].split('/')
    direction = explicit_direction(request.text, operation) or direction
    instruction = dict(region=request.region, operation=operation, direction=direction,
                       intensity=request.intensity, reference='current', selection=request.selection)
    return validate_decision({'status': 'edit', 'instruction': instruction, 'reason': None})


