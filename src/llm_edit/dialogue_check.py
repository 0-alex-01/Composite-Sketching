"""Semantic regression checks using the existing model; no images or training."""
import json

from .dialogue import DialogueState, PROMPT_VERSION, validate_for_request


def check_dialogue_engine(engine):
    report=dict(prompt_version=PROMPT_VERSION,model=engine.metadata,results=[])
    contexts={}

    def check(text,expected,*,context=None,store=None,question_terms=()):
        state=contexts.get(context) if context else DialogueState()
        record=dict(text=text,expected=list(expected),passed=False)
        try:
            if state is None:
                record['blocked']=True
                raise ValueError('Vorherige tatsächliche Modell-Rückfrage fehlte; Folgetest nicht ausführbar.')
            request=state.request(text)
            decision,details=engine.interpret(request)
            record.update(request=json.loads(request),details=details)
            if decision is None:
                raise ValueError(details.get('error','Keine vollständige Modellantwort.'))
            valid=validate_for_request(request,details.get('raw'))
            raw=json.loads(details['raw'])
            actual=[raw[key] for key in ('action','intensity','selection','question')]
            specific=not question_terms or any(term in (raw.get('clarification') or '').lower() for term in question_terms)
            record.update(actual=actual,decision=decision,clarification=raw.get('clarification'),
                          passed=decision==valid and actual==list(expected) and specific)
            if not specific:record['error']='Rückfrage nennt den zu klärenden Formaspekt nicht.'
            if decision==valid and decision['status']=='clarify':
                state.observe(text,decision,details['raw'])
                if store:contexts[store]=state
        except Exception as error:
            record['error']=str(error)
        report['results'].append(record)
        print(('OK: ' if record['passed'] else 'FEHLER: ')+text+' -> '+
              json.dumps({key:record[key] for key in ('actual','clarification','error') if key in record},
                         ensure_ascii=False),flush=True)

    check('Die Augenbrauen waren angewinkelter',('clarify.ambiguous','small','all','change'),
          question_terms=('bogen','dreh','knick','winkel'))
    check('Der Nasenrücken ist schmaler',('nose.bridge_width.decrease','small','all','none'))
    check('Die Nasenflügel sind deutlich größer',('clarify.ambiguous','small','all','change'),
          question_terms=('breit','höher','anheb'))
    check('Die Nasenflügel sind deutlich breiter',('nose.alar_width.increase','strong','all','none'))
    check('Nase breiter',('nose.width.increase','small','all','none'))
    check('Das rechte Auge war höher',('eyes.shift_y.decrease','small','image-right','none'))
    check('Die unterlippe ist deutlich dicker',('lower_lip.lower_thickness.increase','strong','all','none'))
    check('Oberlippe mittel schmaler',('clarify.ambiguous','small','all','axis'),store='lip')
    check('Vertikal',('upper_lip.upper_thickness.decrease','medium','all','none'),context='lip')
    check('Das Auge deutlich größer',('clarify.ambiguous_side','small','all','side'),store='eye')
    check('Bildrechts',('eyes.size.increase','strong','image-right','none'),context='eye')
    check('Die Oberlippen dicke ist deutlich dicker',
          ('upper_lip.upper_thickness.increase','strong','all','none'),context='eye')
    check('Die rechte Unterlippenhälfte war etwas mehr offen',('clarify.unsupported','small','all','unsupported'))
    report['passed']=sum(item['passed'] for item in report['results'])
    report['total']=len(report['results'])
    report['blocked']=sum(bool(item.get('blocked')) for item in report['results'])
    report['executed']=report['total']-report['blocked']
    report['failed']=report['executed']-report['passed']
    report['complete']=True
    print(f"Dialogprüfung: {report['passed']}/{report['total']}. Kein Bild verändert.",flush=True)
    print(f"Ausgeführt: {report['executed']}; davon fehlgeschlagen: {report['failed']}; durch fehlenden Kontext blockiert: {report['blocked']}.",flush=True)
    settings=next((item.get('details',{}).get('generation_settings') for item in report['results']
                   if item.get('details',{}).get('generation_settings')),None)
    if settings:print('Wirksame Generierung:',json.dumps(settings,ensure_ascii=False),flush=True)
    return report
