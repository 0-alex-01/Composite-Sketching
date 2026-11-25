"""Build a self-contained Colab notebook from the frozen local comparison."""
import argparse
import base64
import inspect
import json
from pathlib import Path

from .benchmark import signature
from .catalog import CATALOG
from .colab_runtime import MODEL_ID, MODEL_REVISION, PACKAGES, digest
from .interpreter import INSTRUCTION_SCHEMA, REASONS, validate_decision
from .semantic import NO_EDIT, PROMPT_VERSION, SEMANTIC_SCHEMA, decode_semantic, messages_for

ROOT = Path(__file__).resolve().parents[2]


def build_payload():
    folder = Path(__file__).parent
    contract = '\n'.join((
        'import json',
        'REASONS = '+repr(REASONS),
        'INSTRUCTION_SCHEMA = '+repr(INSTRUCTION_SCHEMA),
        'SEMANTIC_SCHEMA = '+repr(SEMANTIC_SCHEMA),
        'NO_EDIT = '+repr(NO_EDIT),
        'CATALOG = '+repr(tuple(sorted(CATALOG))),
        inspect.getsource(validate_decision),
        inspect.getsource(decode_semantic),
        inspect.getsource(signature)))
    payload = dict(prompt_version=PROMPT_VERSION, system_prompt=messages_for('')[0]['content'],
        schema=SEMANTIC_SCHEMA, contract_source=contract,
        cases_source=(folder/'experiments'/'cases.json').read_text(encoding='utf-8'),
        baselines=[json.loads((folder/'experiments'/name).read_text(encoding='utf-8'))
                   for name in ('qwen25_semantic_v1.json', 'qwen3_semantic_v1.json')])
    payload['integrity'] = {key: digest(value if isinstance(value, str) else json.dumps(value, sort_keys=True))
        for key, value in payload.items() if key != 'baselines'}
    runtime = (folder/'colab_runtime.py').read_text(encoding='utf-8')
    payload['runtime_sha256'] = digest(runtime)
    for baseline in payload['baselines']:
        for field, value in (('system_prompt_sha256', digest(payload['system_prompt'])),
                             ('grammar_sha256', digest(json.dumps(payload['schema'], sort_keys=True))),
                             ('cases_sha256', digest(payload['cases_source']))):
            if baseline[field] != value:
                raise ValueError('Vergleichsbasis verändert: '+field)
    return payload, runtime


def build_notebook():
    payload, runtime = build_payload()
    cells = []

    def add(kind, source):
        cell = dict(cell_type=kind, metadata={}, source=source.splitlines(keepends=True))
        if kind == 'code':
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)

    add('markdown', '# Größeres Sprachmodell für Text → Warping-Anweisung\n\n'
        '**Status: vorbereitet, noch kein Colab-Modellergebnis.**\n\n'
        f'Modell: `{MODEL_ID}`, feste Revision `{MODEL_REVISION}`. '
        '14,8 Milliarden Parameter, 4-Bit NF4, kein Training, kein kostenpflichtiger LLM-Dienst.\n\n'
        '1. In Colab unter **Laufzeit → Laufzeittyp ändern** eine GPU auswählen (T4 mit 16 GB als Ziel).\n'
        '2. In einer frischen Laufzeit **Laufzeit → Alle ausführen** wählen. '
        'Der erste Download umfasst ungefähr 30 GB und benötigt Zeit.\n'
        '3. Am Ende wird ein ZIP mit Rohantworten, Auswertung und Snapshot heruntergeladen. '
        'Diese Datei zurück ins Projekt bringen.\n\n'
        'Das Notebook ist vollständig: kein Repository-Upload, API-Schlüssel oder Google-Drive-Zugriff nötig. '
        'Es enthält nur Testtexte, Code und bisherige Berichte, keine Bilder. '
        'Es bearbeitet selbst keine Bilder. Colab-GPU-Verfügbarkeit ist nicht garantiert. '
        'Ein kostenpflichtiger Colab-Tarif wird nicht automatisch aktiviert.\n\n'
        'Prompt, 136-Regler-Katalog, Sollwerte und 20 Fälle stammen unverändert aus `semantic-v1`. '
        'Kein nachträgliches Korrigieren von Modellentscheidungen anhand deutscher Wortlisten.')
    add('code', 'import subprocess, sys\n'
        f'PACKAGES = {PACKAGES!r}\n'
        "subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet', *PACKAGES], check=True)\n"
        "print('Abhängigkeiten installiert. Bei bereits importierten älteren Paketen die Sitzung neu starten und erneut ausführen.')\n")
    encoded_payload = base64.b64encode(json.dumps(payload, ensure_ascii=False).encode('utf-8')).decode('ascii')
    encoded_runtime = base64.b64encode(runtime.encode('utf-8')).decode('ascii')
    add('code', 'import base64, hashlib, json, types\nfrom pathlib import Path\n'
        f"payload = json.loads(base64.b64decode('{encoded_payload}'))\n"
        f"runtime_source = base64.b64decode('{encoded_runtime}').decode('utf-8')\n"
        "assert hashlib.sha256(runtime_source.encode('utf-8')).hexdigest() == payload['runtime_sha256']\n"
        "runtime = types.ModuleType('colab_llm_runtime')\n"
        "exec(compile(runtime_source, 'colab_llm_runtime.py', 'exec'), runtime.__dict__)\n"
        "runtime.contract_for(payload)\n"
        "print('Snapshot geprüft:', payload['prompt_version'], len(json.loads(payload['cases_source'])), 'Fälle')\n")
    add('markdown', '## Modell auf der GPU laden\n\n'
        'Bei zu wenig VRAM oder freiem Cache-Speicher stoppt diese Zelle mit einer Erklärung. '
        'Es wird nicht automatisch ein kleineres Modell gewählt. '
        'Die ursprünglichen Gewichte werden beim Laden quantisiert; der Download bleibt deshalb groß. '
        'Der Thinking-Modus ist für den Vergleich ausgeschaltet.')
    add('code', "engine = runtime.ColabInterpreter(payload).load()\n"
        "print(json.dumps(engine.metadata, ensure_ascii=False, indent=2))\n")
    add('markdown', '## Unveränderten Vergleich ausführen\n\n'
        'Der JSON-Bericht wird nach jeder Anfrage aktualisiert. Formatfehler und abgebrochene '
        'Antworten zählen als Fehler. Zusätzlich wird jede Bearbeitung gezählt, obwohl eine '
        'Rückfrage oder Nichtänderung erwartet wurde. Diese Kennzahl misst eine falsche '
        'Entscheidung; es werden keine Bilder geändert.')
    add('code', 'from datetime import datetime, timezone\n'
        "run_dir = Path('llm_colab_results') / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')\n"
        "run_dir.mkdir(parents=True, exist_ok=False)\n"
        "report_path = run_dir / 'qwen3_14b_semantic_v1.json'\n"
        "report = runtime.run_benchmark(engine, payload, report_path)\n"
        "from IPython.display import Markdown, display\n"
        "display(Markdown(runtime.comparison_markdown(payload, report)))\n")
    add('markdown', '## Ergebnisse sichern\n\n'
        'Das ZIP enthält auch die fehlgeschlagenen Fälle und die vollständigen Rohantworten. '
        'Falls die Sitzung nach einem Teil des Tests abbricht, kann ein vorhandener Teilbericht '
        'über den Dateibereich heruntergeladen werden. Ein Teilbericht ist kein vollständiger Vergleich.')
    add('code', 'from zipfile import ZipFile, ZIP_DEFLATED\n'
        "(run_dir / 'comparison.md').write_text(runtime.comparison_markdown(payload, report), encoding='utf-8')\n"
        "(run_dir / 'snapshot.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')\n"
        "(run_dir / 'colab_runtime.py').write_text(runtime_source, encoding='utf-8')\n"
        "archive_path = run_dir.with_suffix('.zip')\n"
        "with ZipFile(archive_path, 'w', ZIP_DEFLATED) as archive:\n"
        "    for path in run_dir.iterdir():\n"
        "        archive.write(path, path.name)\n"
        "print('Gesichert:', archive_path.resolve())\n"
        'try:\n    from google.colab import files\n    files.download(str(archive_path))\n'
        'except ImportError:\n    print("ZIP über den Dateibereich herunterladen.")\n')
    add('markdown', '## Eigene Änderung für lokales Warping exportieren\n\n'
        'Hier eine eigene Formulierung eintragen und die Zelle ausführen. Das geladene '
        'Modell wird wiederverwendet. Der Download enthält genau eine Anweisung, '
        'keine Bilder und keine manuell gewählten Zahlenwerte. Auch Rückfragen '
        'können exportiert werden; lokal wird dann kein Bild geändert.\n\n'
        'Im Projekt anwenden: `python -m src.llm_edit --instruction DATEI.json '
        '--image PFAD_ZUM_ORIGINALBILD`. Ohne `--edit` erkennt die vorhandene '
        'MediaPipe-Anbindung unterstützte Merkmale automatisch. '
        'Diese eigenen Anfragen zählen nicht zum eingefrorenen Modellvergleich.\n\n'
        'Die Zelle kann nach dem Laden des Modells direkt ausgeführt werden; '
        'ein erneuter Benchmark ist dafür nicht nötig.')
    add('code', 'from datetime import datetime, timezone\n'
        "text = 'Nase etwas schmaler'\n"
        'decision, details = engine.interpret(text)\n'
        "print(json.dumps({'text': text, 'decision': decision, **details}, ensure_ascii=False, indent=2))\n"
        'if decision is None:\n'
        "    raise ValueError('Keine vollständige gültige Modellantwort; es wird keine Anweisung exportiert.')\n"
        'engine.contract.validate_decision(decision)\n'
        "if engine.contract.decode_semantic(details['raw']) != decision:\n"
        "    raise ValueError('Rohantwort und Entscheidung stimmen nicht überein.')\n"
        'created = datetime.now(timezone.utc)\n'
        "request = dict(schema_version=1, type='warping_request', text=text,\n"
        "    model=engine.metadata, decision=decision, raw=details['raw'], created_utc=created.isoformat())\n"
        "instruction_path = Path('warping_instruction_'+created.strftime('%Y%m%dT%H%M%S_%fZ')+'.json')\n"
        "instruction_path.write_text(json.dumps(request, ensure_ascii=False, indent=2), encoding='utf-8')\n"
        "print('Anweisung für lokales Warping:', instruction_path.resolve())\n"
        'try:\n    from google.colab import files\n    files.download(str(instruction_path))\n'
        'except ImportError:\n    print("Anweisungsdatei über den Dateibereich herunterladen.")\n')
    add('markdown', '## Vergleichsgrenzen und Quellen\n\n'
        'Dieser Lauf verwendet Transformers, NF4 und LM Format Enforcer; die lokalen Läufe '
        'verwendeten llama.cpp und GGUF Q4_K_M. Chat-Template, Quantisierung und erlaubte '
        'Tokenfolgen können sich trotz identischem Prompttext und JSON-Schema unterscheiden. '
        'Laufzeiten auf GPU und CPU sind nicht direkt vergleichbar. '
        'Greedy-Decoding dient hier dem festgelegten Extraktionstest und weicht von den '
        'allgemeinen Sampling-Empfehlungen der Modellkarte ab.\n\n'
        '- [Qwen3-14B](https://huggingface.co/Qwen/Qwen3-14B)\n'
        '- [Bitsandbytes](https://huggingface.co/docs/transformers/quantization/bitsandbytes)\n'
        '- [LM Format Enforcer](https://github.com/noamgat/lm-format-enforcer)\n'
        '- [Colab-Ressourcen](https://research.google.com/colaboratory/faq.html)\n')
    return dict(nbformat=4, nbformat_minor=5, cells=cells,
        metadata=dict(colab=dict(name='qwen3_14b_warping.ipynb', provenance=[]),
            accelerator='GPU', kernelspec=dict(display_name='Python 3', language='python', name='python3'),
            language_info=dict(name='python', version='3.12')))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'notebooks'/'llm_edit'/'qwen3_14b_warping.ipynb')
    args = parser.parse_args()
    notebook = build_notebook()
    for index, cell in enumerate(notebook['cells']):
        cell['id'] = f'llm-colab-{index:02}'
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(notebook, ensure_ascii=False, indent=1)+'\n', encoding='utf-8')
    print(args.output)


if __name__ == '__main__':
    main()
