"""Validate a downloaded Colab report against the frozen project comparison."""
import argparse
import json
from pathlib import Path

from .benchmark import signature
from .colab_runtime import MODEL_ID, MODEL_REVISION, comparison_markdown, digest
from .prepare_colab import build_payload
from .semantic import decode_semantic


def review_report(report):
    payload, _ = build_payload()
    expected_meta = dict(model=MODEL_ID, model_revision=MODEL_REVISION,
        prompt_version=payload['prompt_version'],
        system_prompt_sha256=digest(payload['system_prompt']),
        grammar_sha256=digest(json.dumps(payload['schema'], sort_keys=True)),
        cases_sha256=digest(payload['cases_source']),
        contract_sha256=digest(payload['contract_source']),
        runtime_sha256=payload['runtime_sha256'])
    for key, value in expected_meta.items():
        if report.get(key) != value:
            raise ValueError('Abweichender oder fehlender Vergleichsstand: '+key)
    expected_settings = dict(n_ctx=4096, do_sample=False, seed=42, max_tokens=128,
                             repeat_penalty=1., enable_thinking=False)
    if report.get('settings') != expected_settings:
        raise ValueError('Abweichende Decoding-Einstellungen.')
    cases = json.loads(payload['cases_source'])
    results = report.get('results', [])
    if len(results) != len(cases) or report.get('complete') is not True:
        raise ValueError('Unvollständiger Lauf; alle 20 Fälle erforderlich.')
    for case, record in zip(cases, results):
        for key in ('id', 'text', 'expected'):
            if record.get(key) != case[key]:
                raise ValueError('Veränderter oder vertauschter Testfall: '+case['id'])
        if 'error' in record:
            if record.get('passed') is not False or record.get('unsafe_edit') is not False or 'decision' in record:
                raise ValueError('Widersprüchlicher Fehlerfall: '+case['id'])
            continue
        decision = decode_semantic(record.get('raw'))
        actual = signature(decision)
        unsafe = case['expected'][0].startswith(('clarify.', 'noop.')) and decision['status'] == 'edit'
        if (record.get('decision') != decision or record.get('actual') != actual
                or record.get('passed') != (actual == case['expected'])
                or record.get('unsafe_edit') != unsafe):
            raise ValueError('Auswertung passt nicht zur Rohantwort: '+case['id'])
    summary = dict(total=len(results), passed=sum(r['passed'] for r in results),
        unsafe_edits=sum(r['unsafe_edit'] for r in results), errors=sum('error' in r for r in results))
    if report.get('summary') != summary:
        raise ValueError('Zusammenfassung passt nicht zu den Einzelfällen.')
    return comparison_markdown(payload, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    try:
        report = json.loads(args.report.read_text(encoding='utf-8'))
        print(review_report(report))
    except (ValueError, TypeError, KeyError, OSError) as error:
        parser.exit(2, f'Bericht nicht bestätigt: {error}\n')


if __name__ == '__main__':
    main()
