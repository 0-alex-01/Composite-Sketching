"""One versioned JSON contract for warping, color and bounded beard edits."""
import copy
import json
from pathlib import Path

VERSION=1
PROTOCOL='face-actions-v1'
PROMPT_VERSION='face-actions-v1.5'
GRAMMAR_POLICY='coherent-envelope-v1'
LEVELS=('small','medium','strong')
SIDES=('all','image-left','image-right')
STYLES=('full_beard','moustache','goatee','stubble','beard_only')
HAIRSTYLES=('short','long','straight','curly','wavy')
REASONS=('ambiguous','ambiguous_side','multiple_changes','unsupported','no_change','capabilities')
PALETTES={
    'hair':('black','dark_brown','brown','blond','red','gray','white'),
    'beard':('black','dark_brown','brown','blond','red','gray','white'),
    'iris':('brown','blue','green','gray','hazel'),
}
FACE_OPERATIONS=('jaw_width','jaw_angularity','cheek_width','cheekbone_definition',
                 'chin_width','chin_length','chin_roundness','chin_angularity','forehead_width','forehead_height')
AUTOMATIC_FEATURES=('nose','eyes','lips','eyebrows','mouth','upper_lip','lower_lip','ears')


def obj(properties):
    return dict(type='object',properties=properties,required=list(properties),additionalProperties=False)


def enum(values):return dict(type='string',enum=list(values))


def warp_keys():
    if 'FROZEN_WARP_KEYS' in globals():return FROZEN_WARP_KEYS
    snapshot=Path(__file__).with_name('warp_keys.json')
    if snapshot.is_file():return [tuple(item) for item in json.loads(snapshot.read_text(encoding='utf8'))]
    from src.llm_edit.catalog import CATALOG
    return sorted(key for key in CATALOG if key[0] in AUTOMATIC_FEATURES or
                  key[0]=='face' and key[1] in FACE_OPERATIONS)


def schema(keys=None):
    keys=warp_keys() if keys is None else keys
    shared=dict(intensity=enum(LEVELS),reference=enum(('current',)))
    # Encode tool capabilities before generation, not merely after decoding.
    # Every request still receives the SAME schema; no text selects a branch.
    actions=[]
    for region in sorted({r for r,o in keys}):
        actions.append(obj(dict(tool=enum(('warp',)),region=enum((region,)),
            operation=enum(sorted({o for r,o in keys if r==region})),
            direction=enum(('increase','decrease')),
            selection=enum(SIDES if region in ('eyes','ears','eyebrows') else ('all',)),**shared)))
    for region,colors in PALETTES.items():
        actions.append(obj(dict(tool=enum(('color',)),operation=enum(('recolor',)),
            region=enum((region,)),color=enum(colors),
            selection=enum(SIDES if region=='iris' else ('all',)),**shared)))
    for region in ('hair','beard','iris','skin'):
        actions.append(obj(dict(tool=enum(('color',)),operation=enum(('brightness',)),
            region=enum((region,)),direction=enum(('increase','decrease')),
            selection=enum(SIDES if region=='iris' else ('all',)),**shared)))
    for operation in ('add','remove'):
        actions.append(obj(dict(tool=enum(('inpaint',)),region=enum(('beard',)),
            operation=enum((operation,)),
            style=enum(STYLES if operation=='add' else ('full_beard','moustache','beard_only')),
            color=enum(('current',*PALETTES['beard']) if operation=='add' else ('current',)),
            selection=enum(('all',)),**shared)))
    actions.append(obj(dict(tool=enum(('inpaint',)),region=enum(('hair',)),
        operation=enum(('restyle',)),style=enum(HAIRSTYLES),
        color=enum(('current',*PALETTES['hair'])),selection=enum(('all',)),**shared)))
    # Enforce the SAME cross-field rules as validate(). The model still chooses
    # status and action; no request text selects a branch or repairs an answer.
    null=dict(type='null')
    def envelope(status,action,reason,question):
        return obj(dict(schema_version=dict(type='integer',enum=[VERSION]),status=enum((status,)),
            action=action,reason=reason,question=question))
    return dict(anyOf=[envelope('edit',dict(anyOf=actions),null,null),
        envelope('clarify',null,enum(REASONS[:4]),dict(type='string',minLength=1,maxLength=240)),
        envelope('noop',null,enum(('no_change',)),null),
        envelope('help',null,enum(('capabilities',)),null)])


def validate(value,keys=None):
    """Grammar is not authorization. Check combinations again before any effect."""
    if not isinstance(value,dict) or set(value)!={'schema_version','status','action','reason','question'}:
        raise ValueError('Unvollständiger oder erweiterter Auftragsrahmen.')
    if type(value['schema_version']) is not int or value['schema_version']!=VERSION:
        raise ValueError('Unbekannte Auftragsversion.')
    status,action,reason,question=(value[k] for k in ('status','action','reason','question'))
    if not isinstance(status,str) or (reason is not None and not isinstance(reason,str)):
        raise ValueError('Status und Grund müssen Textwerte sein.')
    if status!='edit':
        allowed={'clarify':REASONS[:4],'noop':('no_change',),'help':('capabilities',)}
        if status not in allowed or action is not None or reason not in allowed[status]:
            raise ValueError('Widersprüchliche Nichtbearbeitung.')
        if status=='clarify':
            if not isinstance(question,str) or not question.strip() or len(question)>240:
                raise ValueError('Konkrete Rückfrage fehlt.')
        elif question is not None:raise ValueError('Unerwartete Rückfrage.')
        return copy.deepcopy(value)
    if reason is not None or question is not None or not isinstance(action,dict):
        raise ValueError('Eine Bearbeitung darf keine Rückfrage enthalten.')
    if not all(isinstance(item,str) for item in action.values()):raise ValueError('Werkzeugparameter müssen Textwerte sein.')
    if action.get('intensity') not in LEVELS or action.get('selection') not in SIDES or action.get('reference')!='current':
        raise ValueError('Ungültige Intensität, Seite oder Referenz.')
    tool,region,operation=(action.get(k) for k in ('tool','region','operation'))
    common={'tool','region','operation','intensity','selection','reference'}
    if tool=='warp':
        expected=common|{'direction'}
        if (region,operation) not in (warp_keys() if keys is None else keys):
            raise ValueError('Dieser Warping-Regler existiert nicht.')
        if action.get('direction') not in ('increase','decrease'):raise ValueError('Ungültige Richtung.')
        if action['selection']!='all' and region not in ('eyes','ears','eyebrows'):
            raise ValueError('Keine Seitenauswahl für diesen Regler.')
    elif tool=='color':
        if operation=='recolor':
            expected=common|{'color'}
            if region not in PALETTES or action.get('color') not in PALETTES[region]:
                raise ValueError('Nicht unterstützte Farbe für diesen Bereich.')
        elif operation=='brightness':
            expected=common|{'direction'}
            if region not in ('hair','beard','iris','skin') or action.get('direction') not in ('increase','decrease'):
                raise ValueError('Ungültige Helligkeitsänderung.')
        else:raise ValueError('Unbekannte Farboperation.')
        if action['selection']!='all' and region!='iris':raise ValueError('Nur Iris unterstützt eine Farb-Seitenauswahl.')
    elif tool=='inpaint':
        expected=common|{'style','color'}
        if region=='hair':
            if operation!='restyle' or action.get('style') not in HAIRSTYLES or action.get('color') not in ('current',*PALETTES['hair']) or action['selection']!='all':
                raise ValueError('Nicht unterstützter Frisurauftrag.')
            if set(action)!=expected:raise ValueError('Zusätzliche oder fehlende Werkzeugparameter.')
            return copy.deepcopy(value)
        if region!='beard' or operation not in ('add','remove') or action.get('style') not in STYLES:
            raise ValueError('Nicht unterstützter Bartauftrag.')
        if operation=='remove' and action['style'] not in ('full_beard','moustache','beard_only'):
            raise ValueError('Zum Entfernen ganzen Bart, Schnurrbart oder Bart ohne Schnurrbart nennen.')
        if action.get('color') not in ('current',*PALETTES['beard']) or (operation=='remove' and action['color']!='current'):
            raise ValueError('Bartfarbe nur beim Hinzufügen angeben; sonst current verwenden.')
        if action['selection']!='all':raise ValueError('Einseitige Bartstile werden noch nicht unterstützt.')
    else:raise ValueError('Unbekanntes Werkzeug; kein automatischer Diffusions-Fallback.')
    if set(action)!=expected:raise ValueError('Zusätzliche oder fehlende Werkzeugparameter.')
    return copy.deepcopy(value)


def unique_fields(pairs):
    result={}
    for key,value in pairs:
        if key in result:raise ValueError('Doppeltes JSON-Feld: '+key)
        result[key]=value
    return result


def decode_semantic(content):return validate(json.loads(content,object_pairs_hook=unique_fields))


def signature(decision):
    value=validate(decision)
    if value['status']!='edit':return [value['status'],value['reason']]
    return value['action']
