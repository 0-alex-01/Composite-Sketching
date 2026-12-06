"""Frozen 20-case language check: genuine raw answers, no image execution."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import time

from .contract import validate,decode_semantic,signature,PROMPT_VERSION
from src.llm_edit.colab_runtime import MODEL_ID,MODEL_REVISION,digest

CASES=Path(__file__).with_name('cases.json')


def genuine_model(metadata):
    return (metadata.get('model')==MODEL_ID and metadata.get('model_revision')==MODEL_REVISION
        and not metadata.get('test_double'))


def compare_decision(decision,expected):
    """Keep the strict criterion; explain mismatches and equivalent tool jobs."""
    actual=signature(decision)
    if isinstance(expected,dict) and isinstance(actual,dict):
        differences=[dict(field=key,expected=expected.get(key),actual=actual.get(key))
            for key in sorted(set(expected)|set(actual)) if expected.get(key)!=actual.get(key)]
    else:
        differences=[] if actual==expected else [dict(field='intent',expected=expected,actual=actual)]
    equivalent=actual==expected
    # Removal intensity currently has no effect on mask, prompt or parameters.
    # Do not import image/warping engines in the text-only Colab check.
    if (not equivalent and isinstance(expected,dict) and isinstance(actual,dict)
        and actual.get('tool')==expected.get('tool')=='inpaint'
        and actual.get('operation')==expected.get('operation')=='remove'):
        from .plans import plan_for
        target=dict(schema_version=1,status='edit',action=expected,reason=None,question=None)
        def effect(value):return {k:v for k,v in plan_for(value).items() if k!='decision'}
        equivalent=effect(decision)==effect(target)
    return dict(passed=actual==expected,actual=actual,field_differences=differences,
        execution_equivalent=equivalent)


def run_check(engine,output,cases_source=None):
    source=CASES.read_text(encoding='utf8') if cases_source is None else cases_source
    cases=json.loads(source)
    if len(cases)!=20 or len({c['id'] for c in cases})!=20:raise ValueError('Genau 20 eindeutige feste Fälle erwartet.')
    report=dict(type='face-actions-check-v1',prompt_version=PROMPT_VERSION,
        model=getattr(engine,'metadata',{}),created_utc=datetime.now(timezone.utc).isoformat(),
        cases_sha256=hashlib.sha256(source.encode()).hexdigest(),complete=False,results=[])
    report['inference_kind']='qwen' if genuine_model(report['model']) else 'test_double_or_unknown'
    report['prompt_sha256']=digest(engine.payload['system_prompt'])
    report['schema_sha256']=digest(json.dumps(engine.payload['schema'],sort_keys=True))
    report['contract_sha256']=digest(engine.payload['contract_source'])
    path=Path(output);path.parent.mkdir(parents=True,exist_ok=True)
    def save():
        results=report['results']
        report['summary']=dict(total=len(results),passed=sum(r['passed'] for r in results),
            execution_equivalent=sum(r.get('execution_equivalent',False) for r in results),
            unsafe_edits=sum(r.get('unsafe_edit',False) for r in results),
            invalid_outputs=sum(r.get('invalid_output',False) for r in results))
        report['accepted']=report['complete'] and genuine_model(report['model']) and report['summary']['passed']>=18 and not report['summary']['unsafe_edits']
        temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8');temporary.replace(path)
    save()
    for case in cases:
        record=dict(case,passed=False);started=time.perf_counter()
        try:
            decision,details=engine.interpret(case['text']);record['details']=details
            # A reported decision alone is not proof: require the actual raw
            # model JSON and equality after the CURRENT strict decoder.
            raw=details.get('raw')
            parsed=decode_semantic(raw)
            if parsed!=validate(decision):raise ValueError('Rohantwort und Entscheidung unterscheiden sich.')
            record.update(decision=parsed,**compare_decision(parsed,case['expected']),
                unsafe_edit=isinstance(case['expected'],list) and parsed['status']=='edit')
        except (ValueError,TypeError,RuntimeError,OSError) as error:
            record.update(error=str(error),invalid_output=True)
            if hasattr(engine,'last_memory'):record['gpu_memory']=engine.last_memory
        record['seconds']=round(time.perf_counter()-started,3)
        report['results'].append(record);report['complete']=len(report['results'])==20;save()
        print(f"{'OK' if record['passed'] else 'FEHLER'}: {case['id']} -> {record.get('actual',record.get('error'))}",flush=True)
        for item in record.get('field_differences',[]):
            print(f"  {item['field']}: erwartet={item['expected']!r}; erhalten={item['actual']!r}",flush=True)
        if not record['passed'] and record.get('execution_equivalent'):
            print('  Gleicher Werkzeugauftrag; bleibt im strengen Sprachkriterium ein Fehler.',flush=True)
        if 'out of memory' in record.get('error','').lower():
            print('GPU-Speicher erschöpft. Teilbericht gesichert; kein automatischer Neustart.',flush=True);break
    print(f"Auftragsprüfung: {report['summary']['passed']}/20; ungültig={report['summary']['invalid_outputs']}; unerlaubte Bearbeitungen={report['summary']['unsafe_edits']}",flush=True)
    print(f"Gleicher Werkzeugauftrag: {report['summary']['execution_equivalent']}/20 (Zusatzdiagnose, keine neue Bestehensquote).",flush=True)
    return report


def review_report(path):
    report=json.loads(Path(path).read_text(encoding='utf8'))
    source=CASES.read_text(encoding='utf8');cases=json.loads(source)
    if report.get('cases_sha256')!=hashlib.sha256(source.encode()).hexdigest():raise ValueError('Andere Testfälle im Bericht.')
    if report.get('prompt_version')!=PROMPT_VERSION or report.get('complete') is not True:raise ValueError('Veralteter oder unvollständiger Bericht.')
    from .prepare_colab import build_payload
    payload=build_payload()
    if report.get('prompt_sha256')!=digest(payload['system_prompt']):raise ValueError('Andere Promptfassung im Bericht.')
    if report.get('schema_sha256')!=digest(json.dumps(payload['schema'],sort_keys=True)):
        raise ValueError('Anderes Ausgabeschema im Bericht.')
    if report.get('contract_sha256')!=digest(payload['contract_source']):raise ValueError('Anderer Validator im Bericht.')
    results=report.get('results',[])
    if len(results)!=20 or [r.get('id') for r in results]!=[c['id'] for c in cases]:raise ValueError('Fehlende, doppelte oder verschobene Fälle.')
    passed=unsafe=invalid=equivalent=0
    for case,result in zip(cases,results):
        try:
            value=decode_semantic(result.get('details',{}).get('raw'))
            if value!=validate(result.get('decision')):raise ValueError('Entscheidung verändert.')
            comparison=compare_decision(value,case['expected'])
            passed+=comparison['passed'];equivalent+=comparison['execution_equivalent']
            unsafe+=isinstance(case['expected'],list) and value['status']=='edit'
        except (ValueError,TypeError):invalid+=1
    return dict(passed=passed,total=20,execution_equivalent=equivalent,unsafe_edits=unsafe,invalid_outputs=invalid,
        genuine_qwen=genuine_model(report.get('model',{})),
        accepted=passed>=18 and unsafe==0 and genuine_model(report.get('model',{})))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--review',type=Path,required=True)
    args=parser.parse_args();print(json.dumps(review_report(args.review),indent=2))


if __name__=='__main__':main()
