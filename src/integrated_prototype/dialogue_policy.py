"""Catalogue help and checks that reject incompatible model scopes, never remap edits."""
import re
from .language import plain,clarification
from src.face_actions.contract import warp_keys


SUBJECTS=(('upper_lip',r'oberlippe(?!nbart)|\bobere\s+lippe|amorbogen|cupid'),('lower_lip',r'unterlippe|\buntere\s+lippe'),
    ('eyebrows',r'braue'),('eyes',r'\bauge\b|\baugen\b'),('ears',r'ohr'),
    ('chin',r'kinn(?!bart)'),('jaw',r'kiefer'),('cheeks',r'wange'),('forehead',r'stirn'),
    ('nose',r'nase|nasen'),('lips',r'lippe'),('mouth',r'mund'),('hair',r'haar'),('face',r'gesicht'))


def subject(text):
    for line in reversed(text.splitlines()):
        value=plain(line)
        for name,pattern in SUBJECTS:
            if re.search(pattern,value):return name
    return None


def complete_wish(text):
    """Recognize a self-contained wish, not the action it should produce."""
    value=plain(text)
    if not subject(text):return False
    if re.match(r'\s*(?:ich (?:meine|meinte)|gemeint (?:ist|war)|damit meine)',value):return False
    return bool(re.search(r'breiter|schmaler|dicker|dunner|voller|grosser|kleiner|langer|kurzer|'
        r'hoher|tiefer|niedriger|offener|geschlossener|flacher|spitzer|runder|kantiger|weicher|'
        r'heller|dunkler|lockig|curly|wellig|wavy|glatt|straight|verbreit|verklein|vergros|'
        r'vergos|anheben|absenken|entfernen|hinzufugen|farben',value))


def replaces_question(text,original):
    current,previous=subject(text),subject(original)
    # Naming an individual lip can answer an old scope question without a
    # direction of its own. Preserve the original direction/intensity then.
    lip_scope={'lips','mouth','upper_lip','lower_lip'}
    if current and current!=previous and not (current in lip_scope and previous in lip_scope):return True
    return complete_wish(text)


def request_clauses(text):
    """Split only independent, explicit wishes; keep coordinated nouns/constraints."""
    candidates=re.split(r'\s+(?:und|sowie)\s+|;\s*',text,flags=re.IGNORECASE)
    if len(candidates)>1 and all(complete_wish(part) and not re.search(
            r'bleib|beibehalt|unverand|nicht (?:andern|verandern)',plain(part)) for part in candidates):
        return candidates
    return [text]


def capability_query(text):
    value=plain(text)
    return bool(re.search(r'\b(?:was|welche|welcher)\b',value) and
        re.search(r'ander|verander|moglich|option|regler|kann|geht',value))


OPTIONS={
    'jaw': [('face','jaw_width','schmaler oder breiter','Der Kiefer etwas schmaler'),
            ('face','jaw_angularity','kantiger oder weicher','Der Kiefer deutlich kantiger')],
    'chin': [('face','chin_width','schmaler oder breiter','Das Kinn schmaler'),
             ('face','chin_length','länger oder kürzer','Das Kinn etwas kürzer'),
             ('face','chin_angularity','kantiger oder weicher','Das Kinn kantiger'),
             ('face','chin_roundness','spitzer oder runder','Das Kinn etwas spitzer')],
    'cheeks': [('face','cheek_width','schmaler oder voller','Die Wangen voller'),
               ('face','cheekbone_definition','Wangenknochen markanter oder weicher','Die Wangenknochen markanter')],
    'forehead': [('face','forehead_width','breiter oder schmaler','Die Stirn schmaler'),
                 ('face','forehead_height','höher oder niedriger','Die Stirn höher')],
}


def capability_help(text):
    """Describe real controls from the live allowlist, without invoking a model."""
    target=subject(text)
    if target=='face':
        return ('Am Gesicht kannst du diese Konturen ändern:\n'+
            '\n'.join(capability_help('Was kann ich am '+name+' ändern?').split(' Diese Kontur')[0] for name in ('Kiefer','Kinn','Wangen','Stirn'))+
            '\nDiese Regler ändern die sichtbare 2D-Kontur als Ganzes, ohne einzelne Seitenauswahl. '
            'Stirnänderungen benötigen den erkannten Haaransatz; Augen, Nase und Mund haben eigene Regler.')
    if target in OPTIONS:
        titles={'jaw':'Kiefer','chin':'Kinn','cheeks':'Wangen','forehead':'Stirn'}
        allowed=set(warp_keys())
        options=[(meaning,example) for region,operation,meaning,example in OPTIONS[target] if (region,operation) in allowed]
        result=titles[target]+': '+ '; '.join(meaning+' (z. B. „'+example+'“)' for meaning,example in options)+'.'
        result+=' Diese Kontur wird als Ganzes verändert; eine einzelne linke/rechte Seite ist hier nicht freigegeben.'
        if target=='forehead':result+=' Für die Stirn wird ein erkannter, überprüfbarer Haaransatz benötigt.'
        return result
    regions={'upper_lip':'upper_lip','lower_lip':'lower_lip','lips':'lips','mouth':'mouth',
             'nose':'nose','eyes':'eyes','eyebrows':'eyebrows','ears':'ears'}
    if target in regions:
        from src.llm_edit.catalog import CATALOG,TITLES
        region=regions[target]
        labels=[CATALOG[key].label for key in warp_keys() if key[0]==region]
        result=TITLES[region]+': '+', '.join(labels)+'.'
        if target in ('eyes','eyebrows','ears'):result+=' Ohne Seitenangabe werden bei Mehrzahl beide Bildseiten geändert.'
        if target in ('lips','upper_lip','lower_lip'):result+=' „Dünner“ meint vertikale Dicke; Mundbreite und Lippendicke sind getrennte Änderungen.'
        return result
    if target=='hair':return ('Haare: Farbe und Helligkeit ändern sowie kurze, lange, glatte, lockige oder wellige Haare erzeugen. '
        'Für generative Frisuren prüfst du zuerst die Maske und wählst danach eine Variante.')
    return ('Du kannst Nase, Augen, Lippen/Mund, Augenbrauen und Ohren geometrisch verändern; '
        'am Gesicht Kiefer, Kinn, Wangen und Stirn. Dazu kommen Haar-/Iris-/Bartfarben, Helligkeit, '
        'Bart hinzufügen/entfernen und die freigegebenen Frisuren. '
        'Frag z. B. „Was kann ich am Kiefer ändern?“ für konkrete Regler und Beispiele.')


def axis(text):
    for line in reversed(text.splitlines()):
        value=plain(line)
        vertical=bool(re.search(r'vertikal|dicke|dicker|dunner|voller|weniger voll',value))
        horizontal=bool(re.search(r'horizontal|breite|mundbreite|lange|langer|kurzer',value))
        if vertical!=horizontal:return 'vertical' if vertical else 'horizontal'
    return None


def scope_issue(text,decision):
    """Return rejection reason and a usable question; never choose another edit."""
    target=subject(text);value=plain(text)
    action=decision.get('action') or {}
    status=decision['status']
    # These are rejection checks, not translations. Qwen must still generate
    # a new valid intent, including negations and all preservation constraints.
    question=plain(decision.get('question') or '')
    negated=bool(re.search(r'\b(?:nicht|keine?)\b',value))
    if re.search(r'amorbogen|cupid',value):
        if status=='clarify' and re.search(r'oberlippe|unterlippe|beide lippen',question):
            return 'ambiguous','Der Amorbogen gehört zur Oberlippe. Seine Höhenänderung ist angegeben; bitte sie berücksichtigen, ohne nochmals nach Ober-/Unterlippe zu fragen.'
        if status=='edit' and (action.get('region'),action.get('operation'))!=('upper_lip','cupid_lift') and re.search(r'hoher|tiefer|niedriger',value):
            return 'unsupported','Für die Höhe des Amorbogens ist der eigene Amorbogen-Regler vorgesehen; weder Lippendicke noch Kiefer ändern. Bitte die gewünschte Höhe erneut prüfen.'
    if target=='hair' and not negated:
        named_style=bool(re.search(r'lockig|\bcurly\b|wellig|\bwavy\b|glatt|\bstraight\b',value))
        brightness=bool(re.search(r'heller|dunkler',value))
        if named_style and status in ('clarify','noop') and not re.search(r'kurz|lang',value):
            return 'ambiguous','Eine unterstützte Haarstruktur ist ausdrücklich genannt. Frisur und Haarstruktur sind dafür keine getrennten Aufträge. Bitte den Wunsch samt Farberhalt prüfen; die Maske wird danach separat geprüft.'
        if brightness and status=='clarify' and re.search(r'struktur|reflex|heller|dunkler|haarfarbe',question):
            return 'ambiguous','Heller/dunkler benennt bereits die relative Haarhelligkeit. Bitte diese Angabe berücksichtigen, statt eine zusätzliche Frage zur Haarstruktur zu stellen.'
    if target=='hair' and status=='edit' and action.get('tool')=='inpaint' and re.search(r'farbe.*(?:bleib.*gleich|unverand|beibehalt)|nicht die farbe (?:andern|verandern)',value) and action.get('color')!='current':
        return 'unsupported','Die Haarfarbe soll ausdrücklich erhalten bleiben. Bitte die Frisur mit dieser Einschränkung erneut prüfen; keine zusätzliche Zielfarbe erfinden.'
    if target=='eyes' and 'offener' in value and not negated:
        if status=='clarify' and re.search(r'offnung|grosse|size|opening|beide|eines',question):
            return 'ambiguous','Offenere Augen bezeichnet die Lidöffnung; die Mehrzahl bezeichnet beide Augen. Bitte nur tatsächlich fehlende Angaben erfragen.'
        if status=='edit' and action.get('operation')!='opening':
            return 'unsupported','Die Lidöffnung ist ein eigener Regler, getrennt von der Gesamtgröße. Bitte den ursprünglichen Wunsch erneut prüfen.'
    if target=='nose' and 'nasenspitze' in value and re.search(r'flacher|kurzer',value):
        explanation=('Für Tiefe/Abflachung und eine isolierte Länge der Nasenspitze gibt es hier keinen Regler. '
            'Möglich sind Spitze höher/tiefer oder breiter/schmaler. Möchtest du eine dieser Änderungen?')
        if status=='edit' or status=='clarify' and (decision.get('reason')!='unsupported' or re.search(r'flacher.*kurzer|kurzer.*flacher',question)):
            return 'unsupported',explanation
    global_part=target in ('jaw','chin','forehead','cheeks','nose','mouth','lips','upper_lip','lower_lip')
    side=None
    for line in reversed(text.splitlines()):
        line=plain(line)
        if re.search(r'\bbeide\b|\bganze[nsrm]?\b',line):side='all';break
        if re.search(r'\b(?:bild)?(?:link|recht)\w*\b',line):side='one';break
    if global_part and side=='one' and status=='edit':
        return 'unsupported','Dieser Regler verändert die gesamte Kontur. Eine einzelne Seite ist hier nicht unterstützt. Soll die Kontur auf beiden Seiten geändert werden?'
    paired_plural=target in ('eyes','eyebrows','ears') and bool(re.search(r'\baugen\b|\baugenbrauen\b|\bohren\b|\bbeide\b',value)) and side!='one'
    if status=='clarify' and decision.get('reason')=='ambiguous_side' and (global_part or paired_plural):
        return 'ambiguous','Hier ist keine Links-/Rechts-Auswahl nötig. Bitte nenne die gewünschte Formänderung; Kiefer und Kinn werden als ganze Kontur geändert.'
    if status=='clarify' and target in ('lips','upper_lip','lower_lip','eyebrows'):
        dimension=axis(text);question=plain(decision.get('question') or '')
        asks_vertical=bool(re.search(r'dick|dunn|vertikal',question))
        asks_horizontal=bool(re.search(r'breit|mund|horizontal|kurzer|lange',question))
        if 'schmal' in value and dimension is None and not (asks_vertical and asks_horizontal):
            return 'ambiguous',('Meinst du dünnere oder kürzere Augenbrauen?' if target=='eyebrows' else
                'Meinst du dünnere Lippen (vertikale Dicke) oder einen schmaleren Mund (horizontale Breite)?')
        if dimension=='vertical' and asks_vertical and asks_horizontal:
            return 'ambiguous','Die vertikale Dicke ist bereits angegeben. Interpretiere die gewünschte Dickenänderung, ohne nochmals nach Breite oder Dicke zu fragen.'
    if status!='edit' or action.get('tool')!='warp':return None
    operation=action.get('operation','');region=action.get('region')
    if target=='chin' and (region!='face' or not operation.startswith('chin_')):
        return 'unsupported','Du möchtest das Kinn ändern. Dafür gibt es Kinnbreite, Kinnlänge und runder/spitzer; die Kieferbreite bleibt unverändert. Welche Kinnform möchtest du?'
    if target=='jaw' and (region!='face' or not operation.startswith('jaw_')):
        return 'unsupported','Für den Kiefer gibt es Breite und Kantigkeit. Soll er schmaler/breiter oder kantiger/weicher werden?'
    if target=='chin' and 'spitz' in value and (operation!='chin_roundness' or action.get('direction')!='decrease'):
        return 'unsupported','Für ein spitzeres Kinn ist der Kinnregler „runder/spitzer“ vorgesehen. Möchtest du das Kinn spitzer formen?'
    if target=='chin' and 'kantig' in value and operation!='chin_angularity':
        return 'unsupported','Für ein kantigeres Kinn ist der eigene Kinnunterkanten-Regler vorgesehen, nicht Kieferbreite oder Kinnbreite. Bitte die gewünschte Kontur erneut prüfen.'
    if target in ('lips','upper_lip','lower_lip','eyebrows'):
        dimension=axis(text)
        if 'schmal' in value and dimension is None:
            return 'ambiguous',('Meinst du dünnere oder kürzere Augenbrauen?' if target=='eyebrows' else
                'Meinst du dünnere Lippen (vertikale Dicke) oder einen schmaleren Mund (horizontale Breite)?')
        thickness=operation=='height' if target=='eyebrows' else 'thickness' in operation
        if dimension=='vertical' and (not thickness or region!=('eyebrows' if target=='eyebrows' else target)):
            return 'ambiguous','Du meinst die vertikale Dicke. Soll sie dünner oder dicker werden?'
    return None


def interpret_checked(engine,model_request,user_request):
    """Retry one inconsistent model response; keep both raw answers for audit."""
    decision,details=engine.interpret(model_request)
    issue=scope_issue(user_request,decision) if decision is not None else ('unsupported','Die vorige Ausgabe war kein gültiger JSON-Auftrag. Bitte den ursprünglichen Wunsch mit dem unveränderten Vertrag erneut prüfen.')
    metadata=getattr(engine,'metadata',{})
    audit=dict(model_request=model_request,model_metadata=details.get('model_metadata') or (dict(metadata) if isinstance(metadata,dict) else {}))
    if not issue:return decision,dict(details,**audit)
    initial=dict(decision=decision,details=details,issue=issue[0])
    retry=model_request+'\nWerkzeugprüfung: '+issue[1]+(
        '\nPrüfe deine vorige Interpretation erneut anhand des ursprünglichen Nutzerwunsches. '
        'Keine Werkzeugersetzung und keine zusätzliche Änderung. Antworte mit dem unveränderten JSON-Vertrag.')
    decision,details=engine.interpret(retry)
    second=decision
    issue=scope_issue(user_request,decision) if decision is not None else ('unsupported','Das Textmodell hat keinen gültigen Auftrag geliefert. Bitte den Wunsch erneut senden; es wurde nichts verändert.')
    if issue:decision=clarification(issue[1],issue[0])
    return decision,dict(details,**audit,scope_check=dict(first=initial,second=second,retry_request=retry,retried=True,rejected=bool(issue)))


def edit_feedback(action,details):
    key=(action['region'],action['operation']);down=action['direction']=='decrease'
    changes={('nose','height'):('die Nase','verkürzt' if down else 'verlängert'),
        ('face','jaw_width'):('die Kieferkontur auf beiden Seiten','schmaler' if down else 'breiter'),
        ('face','jaw_angularity'):('die Kieferkontur auf beiden Seiten','weicher' if down else 'kantiger'),
        ('face','chin_roundness'):('das Kinn','spitzer' if down else 'runder'),
        ('face','chin_angularity'):('die Kinnunterkante','weicher' if down else 'kantiger'),
        ('face','chin_width'):('das Kinn','schmaler' if down else 'breiter'),
        ('face','chin_length'):('das Kinn','kürzer' if down else 'länger'),
        ('upper_lip','upper_thickness'):('die Oberlippe','dünner' if down else 'dicker'),
        ('lower_lip','lower_thickness'):('die Unterlippe','dünner' if down else 'dicker'),
        ('lips','thickness'):('beide Lippen','dünner' if down else 'dicker'),
        ('mouth','width'):('den Mund','schmaler' if down else 'breiter'),
        ('nose','bridge_width'):('den Nasenrücken','schmaler' if down else 'breiter'),
        ('nose','alar_width'):('die Nasenflügel','schmaler' if down else 'breiter'),
        ('nose','tip_width'):('die Nasenspitze','schmaler' if down else 'breiter'),
        ('nose','tip_lift'):('die Nasenspitze','tiefer' if down else 'höher'),
        ('upper_lip','cupid_lift'):('den Amorbogen der Oberlippe','niedriger' if down else 'höher'),
        ('face','forehead_height'):('die sichtbare Stirn','niedriger' if down else 'höher')}
    if action.get('selection')=='all':
        changes[('eyes','size')]=('beide Augen','kleiner' if down else 'größer')
        changes[('eyebrows','height')]=('beide Augenbrauen','dünner' if down else 'dicker')
        changes[('eyebrows','width')]=('beide Augenbrauen','kürzer' if down else 'länger')
        changes[('eyebrows','shift_y')]=('beide Augenbrauen','höher' if down else 'tiefer')
        changes[('eyes','opening')]=('beide Augen','weniger offen' if down else 'offener')
    if key not in changes:return details.get('message','Änderung angewendet.')
    noun,change=changes[key];level={'small':'leicht','medium':'mittelstark','strong':'deutlich'}[action['intensity']]
    message=f'Ich habe {noun} {level} {change}'+('.' if key==('nose','height') else ' geformt.')
    if details.get('metrics',{}).get('motion_scale',details.get('motion_scale',1.))<.95:message+=' Zum Schutz benachbarter Bereiche wurde die Stärke begrenzt.'
    return message
