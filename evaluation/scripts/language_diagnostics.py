"""Preserve inference evidence and distinguish invalid outputs from wrong intents."""
from collections import Counter
import json
import statistics
import time
import traceback

from src.face_actions.contract import validate,signature


def model_input(case):
    context=('Vorheriger bestätigter Auftrag: '+json.dumps(case['last'],ensure_ascii=False)+'\n') if case.get('last') else ''
    return context+'Neuer Wunsch: '+case['text']


def runtime_failure(row):
    return row.get('failure_kind') in ('inference_error','cuda_oom','attention_backend_error')


def score_case(engine,case,*,rules=False):
    started=time.perf_counter();phase='inference'
    row=dict(case,schema_valid=False,passed=False,model_input=case['text'] if rules else model_input(case))
    try:
        decision,details=engine.interpret(case['text'],case.get('last')) if rules else engine.interpret(row['model_input'])
        # Save evidence BEFORE validation. None used to hide the original error
        # behind a generic contract exception and discard the raw model output.
        row['details']=details
        row['decision']=decision
        if decision is None:
            row.update(error=details.get('error','Keine gültige Modellentscheidung.'),
                failure_kind=details.get('failure_kind','no_decision'))
        else:
            phase='validation';validate(decision);actual=signature(decision)
            row.update(schema_valid=True,actual=actual,passed=actual==case['expected'],
                undesired_edit=isinstance(case['expected'],list) and decision['status']=='edit',
                incorrect_edit=decision['status']=='edit' and actual!=case['expected'])
            if not row['passed']:row['failure_kind']='semantic_mismatch'
            if isinstance(actual,dict) and isinstance(case['expected'],dict):
                keys=sorted(set(actual)|set(case['expected']))
                row['fields']={key:key in actual and key in case['expected'] and actual[key]==case['expected'][key] for key in keys}
                row['field_differences']=[dict(field=key,expected=case['expected'].get(key),actual=actual.get(key))
                    for key in keys if not row['fields'][key]]
    except Exception as error:
        row.update(error=str(error),error_type=type(error).__name__,failure_kind=phase+'_error')
        if phase=='inference':
            message=str(error).lower()
            if 'cuda out of memory' in message:row['failure_kind']='cuda_oom'
            elif 'no available kernel' in message or 'no viable backend' in message:row['failure_kind']='attention_backend_error'
            row['traceback']=traceback.format_exc()
            if getattr(engine,'last_inference',None):row['details']=dict(engine.last_inference)
            if getattr(engine,'last_memory',None):row['gpu_memory']=engine.last_memory
    row['seconds']=time.perf_counter()-started
    return row


def summary(results):
    valid=[r for r in results if r.get('schema_valid')]
    technical=[r for r in results if runtime_failure(r)]
    return dict(valid_outputs=len(valid),invalid_outputs=len(results)-len(valid),
        attempted=len(results),evaluated=len(results)-len(technical),runtime_failures=len(technical),
        invalid_responses=sum(not r.get('schema_valid') and not runtime_failure(r) for r in results),
        semantic_errors=sum(not r['passed'] for r in valid),
        inference_errors=len(technical),
        failure_counts=dict(Counter(r['failure_kind'] for r in results if r.get('failure_kind'))),
        median_valid_seconds=statistics.median(r['seconds'] for r in valid) if valid else None)


def print_diagnostics(report,*,limit=3):
    results=report.get('results',[]);counts=summary(results)
    quote=f"{sum(r.get('passed',False) for r in results)}/{counts['evaluated']} exakt" if counts['evaluated'] else 'keine Qualitätsquote'
    print(f"{report['backend']}: {quote}; {counts['runtime_failures']} technische Abbrüche; "
          f"{counts['valid_outputs']} vertragsgültig; {counts['invalid_outputs']} ungültig/ohne Ausgabe; "
          f"{counts['semantic_errors']} inhaltlich abweichend.",flush=True)
    if results and not counts['valid_outputs']:
        print('Kein gültiger Auftrag: Laufzeit/Ausgabe zuerst diagnostizieren; daraus keine Modellrangfolge ableiten.',flush=True)
    if counts['failure_counts']:print('Fehlerarten:',counts['failure_counts'],flush=True)
    for row in [r for r in results if not r.get('passed')][:limit]:
        details=row.get('details',{})
        print(row.get('id','?'),row.get('failure_kind'),row.get('error') or row.get('field_differences') or row.get('actual'),flush=True)
        if details.get('raw') is not None:print('Rohantwort:',repr(details['raw'][:1000]),flush=True)
