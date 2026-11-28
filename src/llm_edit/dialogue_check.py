"""Small semantic regression check against an already loaded production model.

No training, weight reload, image editing or automatic file persistence.
This is deliberately separate from the frozen semantic-v1 benchmark.
"""
import json

from .dialogue import DialogueState, PROMPT_VERSION, decode_dialogue, validate_for_request


def check_dialogue_engine(engine):
    report=dict(prompt_version=PROMPT_VERSION,model=engine.metadata,results=[])
    state=DialogueState()

    def check(text,expected,context):
        request=context.request(text)
        try:
            decision,details=engine.interpret(request)
            actual=json.loads(details['raw'])
            valid=validate_for_request(request,details['raw'])
            passed=decision==valid and actual==expected
            record=dict(text=text,request=json.loads(request),expected=expected,actual=actual,
                        details=details,passed=passed)
        except Exception as error:
            record=dict(text=text,expected=expected,passed=False,error=str(error))
        report['results'].append(record)
        print(('OK: ' if record['passed'] else 'FEHLER: ')+text+' -> '+
              json.dumps(record.get('actual',record.get('error')),ensure_ascii=False),flush=True)
        return record

    side=dict(action='clarify.ambiguous_side',intensity='small',selection='all',question='side')
    first=check('Das Auge deutlich größer',side,state)
    if first['passed']:
        state.observe('Das Auge deutlich größer',decode_dialogue(json.dumps(side)),json.dumps(side))
    # Test the reported topic change using the ACTUAL preceding clarification.
    pending=state.snapshot()['pending']
    check('Die Oberlippen dicke ist deutlich dicker',
          dict(action='upper_lip.upper_thickness.increase',intensity='strong',selection='all',question='none'),state)
    check('Die rechte Unterlippenhälfte war etwas mehr offen',
          dict(action='clarify.unsupported',intensity='small',selection='all',question='unsupported'),state)
    if pending:
        state.pending=pending
        check('Bildrechts',dict(action='eyes.size.increase',intensity='strong',selection='image-right',question='none'),state)
    else:
        report['results'].append(dict(text='Bildrechts',passed=False,error='Vorherige Modell-Rückfrage fehlte; Kontexttest übersprungen.'))
    report['passed']=sum(item['passed'] for item in report['results'])
    report['total']=len(report['results'])
    print(f"Dialogprüfung: {report['passed']}/{report['total']}. Kein Bild verändert.",flush=True)
    return report
