"""Conservative offline German controls; reported separately from Qwen inference."""
from copy import deepcopy
import re
import unicodedata
from src.face_actions.contract import validate

VERSION='german-controls-v1.4'


def plain(text):
    text=text.lower().replace('ß','ss')
    return ''.join(c for c in unicodedata.normalize('NFKD',text) if not unicodedata.combining(c))


def clarification(question,reason='ambiguous'):
    return dict(schema_version=1,status='clarify',action=None,reason=reason,question=question)


def control(text):
    t=plain(text).strip(' .!')
    if re.fullmatch(r'(?:bitte )?(?:mach (?:das )?)?(?:wieder )?(?:ruckgangig|zuruck|undo)(?: machen)?',t):return 'undo'
    if t in ('wiederholen','redo','nochmal wiederherstellen','wiederherstellen'):return 'redo'
    return None


class GermanInterpreter:
    metadata=dict(kind='deterministic_rules',version=VERSION)

    def interpret(self,text,last=None):
        raw=text
        t=plain(text)
        # A few explicit spelling normalizations; never fuzzy-match arbitrary words.
        t=t.replace('nasse','nase').replace('nas ' ,'nase ')
        def finish(value):return validate(value),dict(interpreter=VERSION,kind='deterministic_rules',input=raw)
        def ask(question,reason='ambiguous'):return finish(clarification(question,reason))
        from .dialogue_policy import capability_query,axis
        if capability_query(text):return finish(dict(schema_version=1,status='help',action=None,reason='capabilities',question=None))
        if re.search(r'\b(?:nicht|keine|keiner|keines|nichts)\b',t) and not re.search(r'\b(?:ohne bart|keinen? bart)\b',t):
            return finish(dict(schema_version=1,status='noop',action=None,reason='no_change',question=None))
        if re.search(r'\b(?:nichts andern|nicht verandern|nicht andern|nicht entfernen|nicht breiter|nicht schmaler)\b',t):
            return finish(dict(schema_version=1,status='noop',action=None,reason='no_change',question=None))
        if re.search(r'\b(?:prozent|extrem|maximal|doppelt|halb so)\b|\d+\s*%',t):return ask('Bitte leicht, mittel oder stark wählen.')
        aliases=[('upper_lip',r'oberlippe(?!nbart)'),('lower_lip',r'unterlippe'),('eyebrows',r'braue'),
                 ('nose',r'nase|nasen'),('eyes',r'auge(?!nbraue)|augenabstand'),('ears',r'ohr'),
                 ('lips',r'lippe'),('mouth',r'mund'),('hair',r'haar'),('skin',r'haut'),('beard',r'bart|rasiere'),
                 ('face',r'kiefer|kinn(?!bart)|wange|stirn|gesicht')]
        regions=[name for name,pattern in aliases if re.search(pattern,t)]
        if 'upper_lip' in regions or 'lower_lip' in regions:regions=[r for r in regions if r!='lips']
        if 'eyebrows' in regions:regions=[r for r in regions if r!='eyes']
        if 'beard' in regions and ('oberlippenbart' in t):regions=[r for r in regions if r not in ('upper_lip','lips')]
        if len(set(regions))>1:return ask('Bitte die Änderungen nacheinander nennen. Welcher Bereich zuerst?','multiple_changes')
        level='strong' if re.search(r'\b(?:deutlich|stark|sehr|ziemlich|viel)\b',t) else 'medium' if re.search(r'\b(?:mittel|moderat|massig)\b',t) else 'small'
        side='image-left' if re.search(r'(?:bild)?link',t) else 'image-right' if re.search(r'(?:bild)?recht',t) else 'all'
        if not regions:
            if last and re.search(r'weniger|mehr|noch|doch|nur|link|recht',t):
                action=deepcopy(last)
                if 'weniger' in t and 'direction' in action:action['direction']='increase' if action['direction']=='decrease' else 'decrease'
                if side!='all':action['selection']=side
                action['intensity']=level
                return finish(dict(schema_version=1,status='edit',action=action,reason=None,question=None))
            return ask('Welchen Bereich möchtest du wie verändern?')
        region=regions[0]
        if side!='all' and region not in ('eyes','ears','eyebrows'):
            return ask('Für diesen Bereich unterstützt die lokale Sprachsteuerung keine einseitige Bearbeitung. Bitte die direkte Auswahl verwenden.','unsupported')
        if region=='nose' and re.search(r'nasenspitze|nasenloch|nasenlocher',t):
            return ask('Bitte den konkreten Nasenregler in der direkten Auswahl wählen; eine Teilregion wird hier nicht durch die gesamte Nase ersetzt.','unsupported')
        if region in ('eyes','ears','eyebrows') and side=='all' and re.search(r'\b(?:das|ein|eine|nur das) (?:auge|ohr|augenbraue)\b',t):
            return ask('Welche Bildseite: links oder rechts?','ambiguous_side')
        intensity=level
        action=dict(tool='warp',region=region,operation='width',direction='increase',intensity=intensity,selection=side,reference='current')
        if region not in ('eyes','ears','eyebrows'):action['selection']='all'
        if region=='hair' and re.search(r'kurz|lang|lockig|wellig|glatt',t):
            matches=[style for pattern,style in [('kurz','short'),('lang','long'),('lockig','curly'),('wellig','wavy'),('glatt','straight')] if re.search(pattern,t)]
            if len(matches)>1:return ask('Bitte Haarlänge und Haarstruktur nacheinander ändern.','multiple_changes')
            shade=next((color for word,color in [('dunkelbraun','dark_brown'),('braun','brown'),('schwarz','black'),('blond','blond'),('grau','gray'),('rot','red'),('weiss','white')] if word in t),'current')
            action=dict(tool='inpaint',region='hair',operation='restyle',style=matches[0],color=shade,
                        intensity=level,selection='all',reference='current')
            return finish(dict(schema_version=1,status='edit',action=action,reason=None,question=None))
        decrease=bool(re.search(r'schmaler|schlanker|kleiner|kurzer|kurzen|dunner|weniger voll|naher zusammen|naher (?:am|an den) kopf|weniger absteh|enger|weicher|spitzer',t))
        increase=bool(re.search(r'breiter|grosser|langer|verlangern|\bvoll(?:er|e|en|ere|eren)?\b|dicker|weiter auseinander|markanter|kantiger|absteh|runder|ausgepragt',t))
        if decrease and increase and not re.search(r'weniger (?:voll|absteh)',t):return ask('Soll der Bereich vergrößert oder verkleinert werden?')
        action['direction']='decrease' if decrease else 'increase'
        if re.search(r'hoher|tiefer|niedriger',t):
            if increase or decrease:return ask('Bitte Form und Position in getrennten Schritten ändern.','multiple_changes')
            if region=='face' and 'stirn' in t:
                action.update(operation='forehead_height',direction='increase' if 'hoher' in t else 'decrease')
            elif region in ('nose','eyes','eyebrows','ears'):
                action.update(operation='shift_y',direction='decrease' if 'hoher' in t else 'increase')
            else:return ask('Für diesen Bereich ist diese Höhenänderung noch nicht freigegeben.','unsupported')
            return finish(dict(schema_version=1,status='edit',action=action,reason=None,question=None))
        if region=='beard' and re.search(r'hinzufug|erganz|hatte|hat |wachse|bart dazu|entfern|ohne bart|keinen? bart|rasi|weg',t):
            remove=bool(re.search(r'entfern|ohne bart|keinen? bart|rasi|weg',t))
            style='beard_only' if re.search(r'ohne schnurrbart|schnurrbart behalten',t) else 'moustache' if 'schnurr' in t or 'oberlippenbart' in t else 'goatee' if 'ziegen' in t or 'kinnbart' in t else 'stubble' if 'dreitage' in t or 'stoppel' in t else 'full_beard'
            if remove and style not in ('full_beard','moustache','beard_only'):return ask('Soll der gesamte Bart oder nur der Schnurrbart entfernt werden?')
            shade=next((color for word,color in [('dunkelbraun','dark_brown'),('braun','brown'),('schwarz','black'),('blond','blond'),('grau','gray'),('rot','red'),('weiss','white')] if word in t),'current')
            action=dict(tool='inpaint',region='beard',operation='remove' if remove else 'add',style=style,
                        color='current' if remove else shade,intensity='small' if remove else level,selection='all',reference='current')
            return finish(dict(schema_version=1,status='edit',action=action,reason=None,question=None))
        if region in ('hair','beard','skin') or region=='eyes' and re.search(r'farb|braun|blau|grun|grau|heller|dunkler',t):
            colors=[(r'dunkelbraun','dark_brown'),(r'hellbraun|kastanien|braun','brown'),(r'schwarz','black'),
                    (r'blond','blond'),(r'rot','red'),(r'grau|silber','gray'),(r'weiss','white'),(r'blau','blue'),(r'grun','green')]
            shade=next((color for pattern,color in colors if re.search(pattern,t)),None)
            if shade:
                action=dict(tool='color',region='iris' if region=='eyes' else region,operation='recolor',
                            intensity=level,selection=side if region=='eyes' else 'all',reference='current',color=shade)
            elif re.search(r'heller|dunkler|abdunk|aufhell',t):
                action.update(tool='color',operation='brightness',direction='increase' if re.search(r'heller|aufhell',t) else 'decrease')
                if region=='eyes':action['region']='iris'
            elif region=='beard':
                style='moustache' if 'schnurr' in t or 'oberlippenbart' in t else 'goatee' if 'ziegen' in t or 'kinnbart' in t else 'stubble' if 'dreitage' in t or 'stoppel' in t else 'full_beard'
                remove=bool(re.search(r'entfern|ohne bart|keinen? bart|rasi|weg',t))
                if not remove and not re.search(r'hinzufug|erganz|hatte|hat |wachse|bart dazu',t):return ask('Soll Bart hinzugefügt oder entfernt werden?')
                action=dict(tool='inpaint',region='beard',operation='remove' if remove else 'add',style=style,
                            color='current',intensity='small' if remove else level,selection='all',reference='current')
            else:return ask('Welche Haarfarbe möchtest du? Frisuren benötigen eine generative Bearbeitung.','unsupported')
        elif region=='nose':
            action['operation']='bridge_width' if 'rucken' in t or 'wurzel' in t else 'alar_width' if 'flugel' in t else 'height' if re.search(r'kurzer|langer|kurzen|verlangern',t) else 'width'
        elif region in ('lips','upper_lip','lower_lip','mouth'):
            if re.search(r'\bvoll(?:er|e|en|ere|eren)?\b|dicker|dunner|weniger voll',t) or axis(text)=='vertical':
                action['operation']='upper_thickness' if region=='upper_lip' else 'lower_thickness' if region=='lower_lip' else 'thickness'
                if region=='mouth':action['region']='lips'
            elif 'schmaler' in t and region!='mouth':return ask('Meinst du weniger Mundbreite oder dünnere Lippen?')
        elif region=='eyes':action['operation']='spacing' if re.search(r'abstand|auseinander|zusammen',t) else 'opening' if re.search(r'offener|geschlossener',t) else 'size' if re.search(r'grosser|kleiner',t) else 'width'
        elif region=='eyebrows':
            if 'schmal' in t and axis(text) is None:return ask('Meinst du dünnere oder kürzere Augenbrauen?')
            action['operation']='height' if re.search(r'dicker|dunner',t) or axis(text)=='vertical' else 'width'
        elif region=='ears':
            action['operation']='protrusion' if 'absteh' in t or re.search(r'naher (?:am|an den) kopf',t) else 'size' if re.search(r'grosser|kleiner',t) else 'height' if re.search(r'langer|kurzer',t) else 'shift_y' if re.search(r'hoher|tiefer',t) else 'width'
            if action['operation']=='shift_y':action['direction']='decrease' if 'hoher' in t else 'increase'
        elif region=='face':
            action['operation']=('jaw_angularity' if re.search(r'kiefer|gesicht',t) and re.search(r'kantig|markant|weich',t)
                else 'chin_angularity' if 'kinn' in t and re.search(r'kantig|weich',t)
                else 'chin_roundness' if 'kinn' in t and re.search(r'rund|spitz',t)
                else 'cheekbone_definition' if re.search(r'wangenknochen|wangenkontur',t) and re.search(r'ausgepragt|markant|weich',t) or 'wange' in t and 'weich' in t
                else 'jaw_width' if 'kiefer' in t else 'cheek_width' if 'wange' in t else 'forehead_width' if 'stirn' in t
                else 'chin_length' if 'kinn' in t and re.search(r'langer|kurzer',t) else 'chin_width' if 'kinn' in t else None)
            if action['operation'] is None:return ask('Möchtest du Kiefer, Kinn, Wangen oder Stirnbreite verändern?')
        if action['tool']=='warp' and not (increase or decrease or re.search(r'hoher|tiefer',t)):
            return ask('Soll der Bereich breiter, schmaler, größer oder kleiner werden?')
        try:return finish(dict(schema_version=1,status='edit',action=action,reason=None,question=None))
        except ValueError:return ask('Diese Kombination wird noch nicht unterstützt. Bitte eine andere Änderung wählen.','unsupported')


class LocalQwenActions:
    """Optional real CPU GGUF adapter, loaded only on first explicit use."""
    def __init__(self,path=None):
        self.path=path
        self.model=None

    def interpret(self,text):
        import json,time
        from src.llm_edit.local_model import load_model,DEFAULT_MODEL
        from src.face_actions.prompt import system_prompt,messages_for_request
        from src.face_actions.contract import schema,decode_semantic
        from .resources import require_ram
        if self.model is None:
            require_ram(1_800_000_000,'lokales Qwen')
            self.model=load_model(str(self.path or DEFAULT_MODEL),n_ctx=8192)
        model=self.model
        started=time.perf_counter()
        output=model.create_chat_completion(messages=messages_for_request(system_prompt(),text),
            response_format=dict(type='json_object',schema=schema()),max_tokens=300,temperature=0.,seed=42,repeat_penalty=1.)
        choice=output['choices'][0]
        if choice.get('finish_reason')!='stop':raise ValueError('Qwen-Ausgabe unvollständig; keine Bildänderung.')
        raw=choice['message']['content']
        return decode_semantic(raw),dict(raw=raw,model=str(self.path or DEFAULT_MODEL),seconds=time.perf_counter()-started,kind='real_gguf')
