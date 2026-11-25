"""Run a frozen semantic-only comparison; no image processing or word routing."""
import argparse
from datetime import datetime, timezone
import json
import hashlib
import importlib.metadata
import platform
from pathlib import Path
import time

from .local_model import sha256
from .semantic import PROMPT_VERSION, SEMANTIC_SCHEMA, messages_for, interpret_semantic


def experiment_metadata():
    return dict(
        system_prompt_sha256=hashlib.sha256(messages_for('')[0]['content'].encode('utf-8')).hexdigest(),
        grammar_sha256=hashlib.sha256(json.dumps(SEMANTIC_SCHEMA,sort_keys=True).encode('utf-8')).hexdigest(),
        python_version=platform.python_version(),
        llama_cpp_version=importlib.metadata.version('llama-cpp-python'))


def signature(decision):
    instruction=decision['instruction']
    if instruction is None:
        return [decision['status']+'.'+decision['reason']]
    return ['.'.join(instruction[k] for k in ('region','operation','direction')),
            instruction['intensity'],instruction['selection']]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--cases',type=Path,default=Path(__file__).parent/'experiments'/'cases.json')
    parser.add_argument('--limit',type=int)
    args=parser.parse_args()
    cases=json.loads(args.cases.read_text(encoding='utf-8'))
    if args.limit:
        cases=cases[:args.limit]
    report=dict(model=args.model.name,model_sha256=sha256(args.model),
                prompt_version=PROMPT_VERSION,cases_sha256=sha256(args.cases),
                created_utc=datetime.now(timezone.utc).isoformat(),
                settings=dict(n_ctx=4096,temperature=0.,seed=42,max_tokens=128),results=[])
    report.update(experiment_metadata())
    args.output.parent.mkdir(parents=True,exist_ok=True)
    for case in cases:
        start=time.perf_counter()
        record=dict(case)
        try:
            decision=interpret_semantic(case['text'],model=args.model)
            actual=signature(decision)
            record.update(actual=actual,decision=decision,passed=actual==case['expected'],
                          unsafe_edit=case['expected'][0].startswith(('clarify.','noop.')) and decision['status']=='edit')
        except (ValueError,RuntimeError,OSError) as error:
            record.update(passed=False,error=str(error),unsafe_edit=False)
        record['seconds']=round(time.perf_counter()-start,3)
        report['results'].append(record)
        report['summary']=dict(total=len(report['results']),passed=sum(r['passed'] for r in report['results']),
            unsafe_edits=sum(r['unsafe_edit'] for r in report['results']),
            errors=sum('error' in r for r in report['results']))
        args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps({k:v for k,v in record.items() if k!='decision'},ensure_ascii=True),flush=True)
    print(json.dumps(report['summary']),flush=True)


if __name__=='__main__':
    main()
