"""Build a single uploadable notebook containing the interactive demo's source."""
import argparse
import base64
import copy
import hashlib
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from src.llm_edit.colab_runtime import MODEL_ID, MODEL_REVISION, PACKAGES, digest
from src.llm_edit.prepare_colab import ROOT, build_payload

DEMO_PROMPT_VERSION = 'edit-demo-v1-image-sides'
DEMO_PACKAGES = (*PACKAGES, 'mediapipe==1.2.3', 'ipywidgets==8.1.8', 'numpy', 'pillow', 'matplotlib')


def demo_payload():
    original, _ = build_payload()
    payload = copy.deepcopy(original)
    old = ('Explicit image-left or\n'
           'image-right selects that side; anatomical left/right without image convention\n'
           '=> clarify.ambiguous_side.')
    new = ('Left and right always mean the viewer\'s image-left and image-right in this application,\n'
           'including ordinary German "linkes/rechtes Auge". Do not ask for clarification\n'
           'solely because the word "Bild" is omitted. Explicit anatomical/person-relative\n'
           'side requests => clarify.ambiguous_side; do not silently reinterpret them.')
    if payload['system_prompt'].count(old) != 1:
        raise ValueError('Seitenregel im Ursprungsprompt verändert; Demo-Prompt bewusst aktualisieren.')
    payload['system_prompt'] = payload['system_prompt'].replace(old, new) + (
        '\nApplication availability: this automatic image demo supports only nose, eyes, '
        'eyebrows, lips, upper_lip, lower_lip, mouth. Other regions in the catalog '
        'cannot be executed here; return clarify.unsupported for those requests.\n')
    payload['prompt_version'] = DEMO_PROMPT_VERSION
    for key in payload['integrity']:
        value = payload[key]
        payload['integrity'][key] = digest(value if isinstance(value, str) else json.dumps(value, sort_keys=True))
    # The demo is not an evaluation against the old side convention.
    payload.pop('baselines')
    return payload


def source_files():
    files = [p for p in (ROOT/'src'/'warping').rglob('*.py')
             if not {'.venv', '__pycache__'}.intersection(p.parts)]
    for area, names in {
        'llm_edit': ('__init__.py', 'catalog.py', 'interpreter.py', 'rules.py',
                     'semantic.py', 'local_model.py', 'runner.py', 'colab_runtime.py'),
        'landmarks': ('__init__.py', 'model.py', 'detector.py', 'mapping.py'),
        'edit_demo': ('__init__.py', 'session.py', 'notebook_ui.py', 'diagnostics.py'),
    }.items():
        files.extend(ROOT/'src'/area/name for name in names)
    return sorted(files)


def build_bundle(extra_files=()):
    content = {p.relative_to(ROOT).as_posix(): p.read_bytes() for p in [*source_files(), *extra_files]}
    payload = demo_payload()
    content['demo_payload.json'] = json.dumps(payload, ensure_ascii=False, indent=2).encode('utf-8')
    manifest = dict(schema_version=1, prompt_version=DEMO_PROMPT_VERSION,
        files={name: hashlib.sha256(data).hexdigest() for name, data in content.items()})
    content['bundle_manifest.json'] = json.dumps(manifest, sort_keys=True, indent=2).encode('utf-8')
    buffer = BytesIO()
    with ZipFile(buffer, 'w', ZIP_DEFLATED) as archive:
        for name, data in sorted(content.items()):
            entry = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            entry.compress_type = ZIP_DEFLATED
            archive.writestr(entry, data)
    return buffer.getvalue(), manifest


def build_notebook(extra_files=()):
    bundle, manifest = build_bundle(extra_files)
    bundle_hash = hashlib.sha256(bundle).hexdigest()
    encoded = base64.b64encode(bundle).decode('ascii')
    cells = []

    def add(kind, source):
        cell = dict(cell_type=kind, metadata={}, source=source.splitlines(keepends=True),
                    id=f'edit-demo-{len(cells):02}')
        if kind == 'code':
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)

    add('markdown', '# Interaktiv: Text → Gesichtsänderung mit Fehlerdiagnose\n\n'
        '**Bild hochladen, Wunsch eingeben, Ergebnis ansehen – ohne JSON-Dateien zu übertragen.**\n\n'
        '1. Unter **Laufzeit → Laufzeittyp ändern** eine GPU wählen (T4 mit 16 GB oder größer).\n'
        '2. **Alle ausführen** wählen und warten, bis die Oberfläche erscheint. '
        'Das Modell wird einmal geladen; der erste Download umfasst ungefähr 30 GB.\n'
        '3. Im Colab-Uploaddialog ein Bild auswählen; danach eine einzelne Änderung '
        'in der Oberfläche eingeben.\n\n'
        '**Diese Version führt außerdem einmal automatisch einen Direkttest '
        '„Oberlippe vertikal deutlich schmaler.“ aus und zeigt dessen Ergebnis '
        'als normale Zellenausgabe. Anschließend wird eine Diagnose-ZIP '
        'heruntergeladen. Bei einem Fehler diese ZIP zur Auswertung bereitstellen.**\n\n'
        'Für diese Demo werden das ausgewählte Bild und der Text in deiner Colab-Laufzeit '
        'verarbeitet. Ohne Auswahl wird kein persönliches Bild hochgeladen. '
        'Das Notebook enthält nur den benötigten Projektcode, keine Beispielbilder, '
        'Zugangsdaten oder Modellgewichte. Kein API-Schlüssel, Google-Drive-Zugriff '
        'oder zusätzlicher Webserver nötig.\n\n'
        'Nach dem Start arbeitet die Texteingabe mit demselben geladenen Modell. '
        'Jede Änderung wird auf das hochgeladene Original angewendet; ein mehrstufiger '
        'Rückfragedialog und aufeinander aufbauende Bearbeitungen sind noch nicht enthalten.')
    add('code', 'import os, subprocess, sys\n'
        "os.environ.setdefault('MPLBACKEND', 'Agg')\n"
        "os.environ.setdefault('TF_FORCE_GPU_ALLOW_GROWTH', 'true')\n"
        "os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')\n"
        f'PACKAGES = {DEMO_PACKAGES!r}\n'
        "subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet', *PACKAGES], check=True)\n"
        "try:\n    from google.colab import output\n    output.enable_custom_widget_manager()\n"
        'except ImportError:\n    pass\n')
    add('code', 'import base64, hashlib, json\nfrom io import BytesIO\n'
        'from pathlib import Path\nfrom zipfile import ZipFile\n'
        f"bundle = base64.b64decode('{encoded}')\n"
        f"BUNDLE_SHA256 = '{bundle_hash}'\n"
        "assert hashlib.sha256(bundle).hexdigest() == BUNDLE_SHA256\n"
        "demo_root = (Path('composite_edit_demo') / BUNDLE_SHA256[:12]).resolve()\n"
        'with ZipFile(BytesIO(bundle)) as archive:\n'
        '    for item in archive.infolist():\n'
        '        target = (demo_root / item.filename).resolve()\n'
        '        if not target.is_relative_to(demo_root):\n'
        "            raise ValueError('Ungültiger Pfad im Projektpaket.')\n"
        '        target.parent.mkdir(parents=True, exist_ok=True)\n'
        '        target.write_bytes(archive.read(item))\n'
        "manifest = json.loads((demo_root/'bundle_manifest.json').read_text(encoding='utf-8'))\n"
        "for name, expected in manifest['files'].items():\n"
        '    assert hashlib.sha256((demo_root/name).read_bytes()).hexdigest() == expected, name\n'
        'for name, module in list(sys.modules.items()):\n'
        "    if name.startswith('src.') and getattr(module, '__file__', None):\n"
        '        if not Path(module.__file__).resolve().is_relative_to(demo_root):\n'
        "            raise RuntimeError('Projektcode aus einem anderen Ordner ist bereits geladen. Bitte eine frische Laufzeit verwenden.')\n"
        'if str(demo_root) not in sys.path:\n    sys.path.insert(0, str(demo_root))\n'
        "payload = json.loads((demo_root/'demo_payload.json').read_text(encoding='utf-8'))\n"
        "from src.llm_edit.colab_runtime import contract_for\ncontract_for(payload)\n"
        "print('Projektcode geprüft:', len(manifest['files']), 'Dateien; Prompt:', payload['prompt_version'])\n")
    add('markdown', '## Modelle einmalig vorbereiten\n\n'
        f'Verwendet wird `{MODEL_ID}` mit fester Revision `{MODEL_REVISION}` und NF4-Quantisierung. '
        'Die vorhandene CPU-MediaPipe-Erkennung liefert die Landmarken. '
        'Ein bereits in dieser Sitzung geladenes passendes `engine`-Objekt wird '
        'weiterverwendet. Der Modellvergleich muss nicht erneut ausgeführt werden.')
    add('code', 'from src.landmarks.model import download_model\n'
        'from src.llm_edit.colab_runtime import ColabInterpreter, MODEL_ID, MODEL_REVISION, contract_for\n'
        'download_model()\n'
        "existing = globals().get('engine')\n"
        "if existing is not None and getattr(existing, 'model', None) is not None:\n"
        "    if existing.metadata.get('model') != MODEL_ID or existing.metadata.get('model_revision') != MODEL_REVISION:\n"
        "        raise RuntimeError('Ein anderes Modell ist bereits geladen. Bitte eine frische Sitzung verwenden.')\n"
        '    engine = existing\n    engine.payload = payload\n'
        '    engine.contract = contract_for(payload)\n'
        "    print('Bereits geladenes Qwen3-14B wird wiederverwendet.')\n"
        'else:\n    engine = ColabInterpreter(payload).load()\n'
        "print('Bereit. Bei weiteren Wünschen nur die Oberfläche verwenden.')\n")
    add('markdown', '## Bild hochladen und bearbeiten\n\n'
        'Automatische Bereiche: **Nase, Augen, Augenbrauen, Lippen, Oberlippe, '
        'Unterlippe und Mund**. Verwende zunächst ein Bild mit genau einem gut '
        'sichtbaren Gesicht. Links/rechts meint die Ansicht im Bild.\n\n'
        'Beispiele: „Nase leicht schmaler“, „Oberlippe deutlich dünner“, '
        '„Das rechte Auge mittel größer“. Bei einer Rückfrage bleibt das Bild '
        'unverändert. Der Download-Button sichert das letzte erfolgreiche '
        'Ergebnis mit Original, Vergleich und Anweisungsprotokoll.\n\n'
        'Die nächste Zelle öffnet zuerst den nativen Colab-Dateiupload. '
        'Nach der Übertragung erscheint die Oberfläche mit dem Bild und aktivem '
        'Anwenden-Button. Für ein anderes Bild diese Zelle erneut ausführen; '
        'das LLM wird dabei nicht neu geladen.')
    add('code', 'from src.edit_demo.session import EditSession\n'
        'from src.edit_demo.notebook_ui import NotebookEditor\n'
        "previous_editor = globals().get('editor')\n"
        'if previous_editor is not None:\n    previous_editor.close()\n'
        "session = EditSession(engine, demo_root/'workspace',\n"
        "    prompt_version=payload['prompt_version'], bundle_sha256=BUNDLE_SHA256)\n"
        'from google.colab import files\n'
        'uploaded = files.upload()\n'
        'if len(uploaded) != 1:\n'
        "    raise ValueError('Bitte genau ein Bild auswählen und die Zelle bei Bedarf erneut ausführen.')\n"
        'filename, content = next(iter(uploaded.items()))\n'
        'session.set_image(content, filename)\n'
        'editor = NotebookEditor(session, widget_upload=False).display()\n')
    add('markdown', '## Direkttest ohne Widget-Button\n\n'
        'Diese Zelle verwendet dieselbe Session und dasselbe geladene Modell, '
        'läuft aber direkt als normale Notebook-Zelle. Jede Phase wird sofort '
        'ausgegeben. Dadurch lässt sich ein Fehler bei Inferenz/Geometrie von '
        'einem Widget- oder Anzeigefehler unterscheiden. Der Text ist hier '
        'änderbar. Bei sehr langer Verarbeitung die letzte angezeigte Phase '
        'beachten; gegebenenfalls die Zellenausführung unterbrechen und danach '
        'die Diagnosezelle ausführen. Kein Modellneuladen nötig.')
    add('code', 'from src.edit_demo.diagnostics import run_direct\n'
        "DIRECT_TEST_TEXT = 'Oberlippe vertikal deutlich schmaler.'\n"
        'if editor.busy:\n'
        "    print('Es läuft bereits eine Anfrage. Keine zweite Anfrage gestartet.')\n"
        'else:\n'
        '    editor._set_busy(True)\n'
        "    editor._message('Direkttest läuft; Phasen und Ergebnis erscheinen unter dieser Zelle.')\n"
        '    try:\n'
        '        direct_outcome = run_direct(session, DIRECT_TEST_TEXT)\n'
        '        if direct_outcome is None:\n'
        "            editor._message('Der Direkttest meldet einen Fehler. Details stehen in der Zellenausgabe und Diagnose-ZIP.')\n"
        '        else:\n'
        '            editor.show_outcome(direct_outcome)\n'
        '    finally:\n'
        '        editor._set_busy(False)\n')
    add('markdown', '## Gespeichertes Ergebnis anzeigen und herunterladen\n\n'
        'Diese Zelle zeigt das letzte gespeicherte Ergebnis ausdrücklich als PNG '
        'an und lädt das Ergebnisarchiv herunter. Sie ruft weder das LLM noch '
        'Warping erneut auf. Nach weiteren Button-Anfragen kann sie erneut '
        'ausgeführt werden. Auch bei einer leeren Widget-Vorschau lässt sich '
        'das Bild so direkt herunterladen. Die Ausgabe prüft zusätzlich, ob '
        'die Datei lesbar ist und sich ihre Pixel vom Original unterscheiden.')
    add('code', 'from src.edit_demo.diagnostics import show_saved_result\n'
        'show_saved_result(session)\n'
        'if session.last_edit is not None:\n'
        '    result_zip = session.result_archive()\n'
        "    print('Ergebnis-ZIP:', result_zip)\n"
        '    from google.colab import files\n'
        '    files.download(str(result_zip))\n')
    add('markdown', '## Diagnose sichern – auch ohne erfolgreiches Ergebnis\n\n'
        'Diese Zelle lässt sich nach einem Fehler oder einer langen Anfrage '
        'erneut ausführen. Die ZIP enthält Phasenprotokoll, JSON-Antworten, '
        'Zeiten, Fehler samt Traceback, Bildgröße, Paket-/Modellstand und '
        'Taskzustand. **Keine Bilddateien, Modellgewichte oder Umgebungsvariablen** '
        'werden beigefügt. Die eingegebenen Textwünsche stehen im Protokoll. '
        'Falls der automatische Download blockiert wird, die ausgegebene ZIP '
        'im Colab-Dateibereich herunterladen.')
    add('code', 'from src.edit_demo.diagnostics import diagnostic_archive, snapshot\n'
        'status = snapshot(session, editor)\n'
        "print(json.dumps({key: status[key] for key in ('image_size','progress','landmark_features','result_file','last_error','ui')}, ensure_ascii=False, indent=2))\n"
        'diagnostic_zip = diagnostic_archive(session, editor)\n'
        "print('Diagnose-ZIP:', diagnostic_zip)\n"
        'from google.colab import files\n'
        'files.download(str(diagnostic_zip))\n')
    add('markdown', '## Technischer Stand\n\n'
        f'Diese Demo enthält {len(manifest["files"])} Quell-/Snapshotdateien mit Hashprüfung. '
        'Die LLM-Inferenz verwendet die vorhandene Colab-Anbindung, die Validierung '
        'und Zahlenzuordnung stammen aus `src/llm_edit`, die Bildbearbeitung aus '
        '`src/warping`. Die aktuellen Faktorstufen sind nominal ±8/16/24 %, '
        'mit den bestehenden Regler- und Geometriegrenzen.\n\n'
        'Die Demo verwendet eine eigene Promptversion: gewöhnliches links/rechts '
        'bezeichnet jetzt die Bildseite; nicht automatisch annotierbare Bereiche '
        'werden als nicht unterstützt behandelt. Die eingefrorenen Modellvergleiche '
        'und ihre Ergebnisse werden nicht verändert. Für diesen neuen Prompt '
        'liegt noch keine neue GPU-Erfolgsquote vor.\n\n'
        'Colab-Sitzungen und GPU-Verfügbarkeit sind begrenzt. Ergebnisse vor dem '
        'Beenden herunterladen. Das ist ein interaktiver Notebook-Prototyp für '
        'eine Person, kein dauerhaft erreichbarer Dienst.\n\n'
        '- [Colab-FAQ](https://research.google.com/colaboratory/faq.html)\n'
        '- [Qwen3-14B](https://huggingface.co/Qwen/Qwen3-14B)\n'
        '- [MediaPipe Python](https://developers.google.com/edge/mediapipe/solutions/setup_python)\n'
        '- [Notebook-Widgets](https://ipywidgets.readthedocs.io/en/stable/examples/Widget%20List.html)\n')
    return dict(nbformat=4, nbformat_minor=5, cells=cells,
        metadata=dict(accelerator='GPU', colab=dict(name='interactive_edit.ipynb', provenance=[]),
            kernelspec=dict(display_name='Python 3', language='python', name='python3'),
            language_info=dict(name='python')))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'notebooks'/'edit_demo'/'interactive_edit.ipynb')
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(build_notebook(), ensure_ascii=False, indent=1)+'\n', encoding='utf-8')
    print(args.output)


if __name__ == '__main__':
    main()
