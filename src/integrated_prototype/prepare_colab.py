"""Build the standalone integrated Colab notebook from checked-in project code."""
import base64
import hashlib
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
import tomllib

ROOT = Path(__file__).resolve().parents[2]


def bundle():
    files = {'src/__init__.py': b''}
    for package in ('integrated_prototype', 'appearance', 'landmarks', 'segmentation',
                    'face_actions', 'llm_edit', 'warping', 'experimental_lab', 'data_pipeline', 'face_retrieval',
                    'inpainting','kontext','maskgan'):
        for path in (ROOT / 'src' / package).rglob('*'):
            relative = path.relative_to(ROOT)
            if any(part in ('.venv', '__pycache__', 'models', '.cache') for part in relative.parts):
                continue
            if path.suffix not in ('.py', '.json', '.html', '.css', '.js') or path.name == 'prepare_colab.py' and package == 'integrated_prototype':
                continue
            if path.is_file():
                files[relative.as_posix()] = path.read_bytes()
    files['src/landmarks/uv.lock'] = (ROOT/'src/landmarks/uv.lock').read_bytes()
    files['manifest.json'] = json.dumps({name: hashlib.sha256(data).hexdigest()
        for name, data in files.items()}, sort_keys=True).encode()
    stream = BytesIO()
    with ZipFile(stream, 'w', ZIP_DEFLATED) as archive:
        for name, data in sorted(files.items()):
            entry = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            entry.compress_type = ZIP_DEFLATED
            archive.writestr(entry, data)
    return stream.getvalue()


def build_notebook():
    from src.llm_edit.colab_runtime import PACKAGES
    lock = tomllib.loads((ROOT / 'uv.lock').read_text(encoding='utf-8'))
    facer_git = next(item['source']['git'] for item in lock['package'] if item['name'] == 'pyfacer')
    facer_url, facer_commit = facer_git.split('#')
    facer_url = facer_url.split('?')[0]
    landmarks = tomllib.loads((ROOT / 'src/landmarks/pyproject.toml').read_text(encoding='utf-8'))
    mediapipe = next(item for item in landmarks['project']['dependencies'] if item.startswith('mediapipe'))
    packages = list(PACKAGES) + ['diffusers>=0.35,<0.37', 'safetensors>=0.4',
        'pillow', 'numpy', 'scipy>=1.11', 'matplotlib', 'sentencepiece', 'ipywidgets>=8,<9',
        mediapipe, 'ultralytics==8.3.235', f'pyfacer @ git+{facer_url}@{facer_commit}']
    cells = []

    def add(kind, source):
        cell = dict(cell_type=kind, metadata={}, source=source.splitlines(keepends=True))
        if kind == 'code':
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)

    add('markdown', '# Integrierter Gesichtsprototyp – vollständig in Colab\n\n'
        'Dieses Notebook enthält den benötigten Projektcode. Nur diese Datei in Google Colab hochladen, '
        'unter **Laufzeit → Laufzeittyp ändern** eine GPU und **Laufzeitversion 2026.07 (Python 3.12)** '
        'wählen und alle Zellen ausführen. Die Projekt-Landmarkenumgebung ist auf Python 3.12 begrenzt; '
        'die aktuelle Colab-Standardlaufzeit mit Python 3.13 ist für diesen Snapshot nicht freigegeben. '
        'Kein Repository-Clone, lokaler Server, '
        'zweites Notebook, Tunnel oder Verbindungscode nötig. Bilder bleiben in dieser Colab-Laufzeit.\n\n'
        'Qwen3-14B (vorhandene NF4-Konfiguration) und SDXL laden erst beim ersten entsprechenden Wunsch. '
        'Beide Modelle teilen eine GPU; ihr gemeinsamer Speicherbedarf wurde hier noch nicht gemessen. '
        'Eine größere GPU-Laufzeit bietet mehr Spielraum. Ein T4-Lauf ist nicht als erfolgreich nachgewiesen. '
        'Der vorhandene Qwen-Lader prüft mindestens 14 GiB Gesamtspeicher, 12 GiB frei vor dem Laden und '
        '35 GiB freien Cache für noch nicht heruntergeladene Gewichte. SDXL benötigt zusätzlich Speicher '
        'und verwendet die vorhandene CPU-Offload-Konfiguration.\n\n'
        'Eine Änderung pro Schritt; mehrere unabhängige Wünsche werden zunächst geklärt. '
        'Masken vor Anwendung visuell bestätigen. Undo/Redo/Reset benötigen keine neue Inferenz. '
        'GPU-Inferenz und vollständiger Colab-Frontend-Lauf sind noch offen; lokale Adaptertests '
        'sind kein Modellqualitätsnachweis.')
    add('code', 'import subprocess, sys\n'
        "print('Python:', sys.version, flush=True)\n"
        'if sys.version_info[:2] != (3, 12):\n'
        "    raise RuntimeError('Dieses Notebook erwartet Python 3.12. In Colab: Laufzeit → Laufzeittyp ändern → Laufzeitversion 2026.07 wählen, GPU beibehalten und neu verbinden. Es wurden noch keine Pakete installiert.')\n"
        f'PACKAGES = {packages!r}\n'
        "print('Pakete werden installiert; dies kann einige Minuten dauern.', flush=True)\n"
        "installation = subprocess.run([sys.executable, '-m', 'pip', 'install', '--verbose', *PACKAGES], capture_output=True, text=True)\n"
        'if installation.returncode:\n'
        "    print(installation.stdout, flush=True)\n"
        "    print(installation.stderr, flush=True)\n"
        "    raise RuntimeError('Paketinstallation fehlgeschlagen. pip-Diagnose:\\n' + (installation.stdout + '\\n' + installation.stderr)[-10000:])\n"
        "print('Paketinstallation abgeschlossen.', flush=True)\n"
        'import torch\n'
        "if not torch.cuda.is_available():\n    raise RuntimeError('In Colab eine GPU-Laufzeit wählen.')\n"
        "print('GPU:', torch.cuda.get_device_name(0))\n"
        'from google.colab import output\noutput.enable_custom_widget_manager()\n')
    data = bundle()
    checksum = hashlib.sha256(data).hexdigest()
    add('code', 'import base64, hashlib, io, json, sys, zipfile\nfrom pathlib import Path\n'
        f'BUNDLE_SHA256 = {checksum!r}\n'
        f'_bundle = base64.b64decode({base64.b64encode(data).decode()!r})\n'
        'assert hashlib.sha256(_bundle).hexdigest() == BUNDLE_SHA256\n'
        "ROOT = Path('/content/integrated_prototype') / BUNDLE_SHA256[:12]\n"
        'ROOT.mkdir(parents=True, exist_ok=True)\n'
        'with zipfile.ZipFile(io.BytesIO(_bundle)) as archive:\n'
        '    archive.extractall(ROOT)\n'
        "for name, expected in json.loads((ROOT / 'manifest.json').read_text()).items():\n"
        '    assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected, name\n'
        "if 'src' in sys.modules:\n"
        "    loaded = getattr(sys.modules['src'], '__file__', None)\n"
        "    if loaded is None or Path(loaded).resolve() != (ROOT / 'src/__init__.py').resolve():\n"
        "        raise RuntimeError('Andere Projektversion bereits importiert. Frische Laufzeit verwenden.')\n"
        'if str(ROOT) not in sys.path:\n    sys.path.insert(0, str(ROOT))\n'
        "print('Quellpaket geprüft:', BUNDLE_SHA256[:12])\n")
    add('code', 'from src.integrated_prototype.colab_runtime import create_session\n'
        'from src.integrated_prototype.notebook_ui import launch\n'
        "if 'session' not in globals():\n"
        "    session = create_session(Path('/content/integrated_prototype_runs'))\n"
        'session = launch(session, colab=True)\n')
    add('markdown', '## Bedienung und Reproduzierbarkeit\n\n'
        'Bild hochladen, Wunsch vorbereiten, gegebenenfalls Maske bestätigen und anwenden. '
        'Der erste Textwunsch lädt Qwen, das erste Inpainting lädt SDXL. Bildrevisionen, '
        'Modellinstanzen und Segmentierer bleiben während der Sitzung erhalten. '
        'Weitere Änderungen verwenden den aktuellen Bildstand. Unter Entwickleransicht sind '
        'JSON-Aufträge, Diagnose, eigene Masken und die vorhandenen manuellen Inpainting-Presets erreichbar.\n\n'
        'PNG exportieren startet einen Colab-Download. Laufartefakte und JSON-Protokoll liegen unter '
        '`/content/integrated_prototype_runs`. Vor dem Beenden bei Bedarf über den Colab-Dateibrowser sichern. '
        'Laufzeitverlust entfernt den Verlauf. Keine automatische Drive-Einbindung.\n\n'
        'Der Code ist als SHA-256-geprüfter Snapshot eingebettet. Qwen-Modellrevision, Qwen-Pakete, '
        'MediaPipe-Version und FACER-Commit stammen aus der bestehenden Projektkonfiguration. '
        'Colabs vorinstalliertes CUDA-PyTorch bleibt erhalten; einige Bild-/Notebookabhängigkeiten '
        'haben Versionsbereiche. Das ist kein vollständiger Colab-Lockfile. '
        'Falls Colab nach Paketinstallation einen Neustart verlangt, Laufzeit neu starten und danach '
        'die Quellpaket- und Oberflächenzelle ausführen.\n\n'
        'Bekannte Grenzen: keine automatische Zerlegung mehrerer Änderungen; keine neue '
        'Sprachqualitätsmessung; Maskenkorrektur durch PNG-Upload statt Zeichnen; gemeinsame '
        'GPU-Speichernutzung noch nicht praktisch geprüft. Experimentelle Kontur-/Haargeometrie '
        'bleibt in den bisherigen Notebooks.')
    return dict(cells=cells, nbformat=4, nbformat_minor=4, metadata=dict(
        kernelspec=dict(display_name='Python 3', language='python', name='python3'),
        language_info=dict(name='python'), colab=dict(name='integrated_prototype.ipynb')))


def main():
    for name, notebook in (('integrated_colab_ui.ipynb', build_notebook()),
                           ('integrated_prototype.ipynb', build_service_notebook())):
        target = ROOT / 'notebooks' / name
        target.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
        print(target)


def build_service_notebook():
    """The primary notebook now hosts models for the local browser UI."""
    import ast
    base = build_notebook()
    source = ''.join(base['cells'][1]['source'])
    assignment = next(node for node in ast.parse(source).body if isinstance(node, ast.Assign)
                      and any(isinstance(target, ast.Name) and target.id == 'PACKAGES' for target in node.targets))
    packages = [item for item in ast.literal_eval(assignment.value)
                if not item.startswith(('pyfacer', 'mediapipe', 'ultralytics', 'ipywidgets'))]
    source = '\n'.join('PACKAGES = ' + repr(packages) if line.startswith('PACKAGES = ') else line
                       for line in source.splitlines())
    source = source.split('from google.colab import output')[0]
    cells = []

    def add(kind, text):
        cell = dict(cell_type=kind, metadata={}, source=text.splitlines(keepends=True))
        if kind == 'code': cell.update(execution_count=None, outputs=[])
        cells.append(cell)

    add('markdown', '# GPU-Modelle für das lokale Gesichter Studio\n\n'
        'Die Oberfläche läuft auf deinem Rechner unter **http://localhost:8766**. '
        'Lokal starten: `.venv/Scripts/python.exe -m src.integrated_prototype`. '
        'Dieses Notebook stellt ausschließlich die vorhandenen Qwen- und SDXL-Dienste bereit. '
        'Keine Bildbearbeitung über Notebookwidgets.\n\n'
        'In Colab eine GPU und Laufzeitversion **2026.07 (Python 3.12)** wählen. '
        'Die folgenden Zellen ausführen, anschließend die zwei Dienst-Adressen und Codes '
        'in der lokalen Oberfläche unter **Colab verbinden** eintragen. '
        'Keine FACER-/MediaPipe-Installation in Colab nötig: Segmentierung und Warping laufen lokal.\n\n'
        'Eine exklusive Modellverwaltung gibt Qwen vor SDXL und SDXL vor Qwen frei. '
        'Das vermeidet gleichzeitige große GPU-Modelle, benötigt beim Wechsel aber erneutes Laden aus dem Cache. '
        'Alternativ die vorhandenen getrennten Dienstnotebooks verwenden. '
        'Qwen prüft seine bestehenden Speichergrenzen. SDXL lädt erst bei der ersten '
        'Bildgenerierung mit dem vorhandenen CPU-Offload. Bei Cloudflare-Limits nicht '
        'wiederholt in kurzen Abständen neue Tunnel starten. Die bestehenden '
        'Dienstnotebooks dokumentieren den alternativen ngrok-Weg.\n\n'
        'Für den extern erreichbaren GPU-Dienst eine dafür geeignete Colab-Laufzeit '
        'verwenden. [Colab-Nutzungsbedingungen und Grenzen](https://research.google.com/colaboratory/faq.html).')
    add('code', source + '\n')
    cells.append(base['cells'][2])
    add('code', 'from src.integrated_prototype.model_pool import ModelPool,ManagedActions,ManagedInpainter\n'
        'ALLOW_MODEL_DOWNLOAD=False  # beim ersten bewussten Gewichtsdownload True setzen\n'
        "if 'model_pool' not in globals(): model_pool=ModelPool()\n"
        'engine=ManagedActions(model_pool,allow_download=ALLOW_MODEL_DOWNLOAD)\n'
        'gpu_inpainter=ManagedInpainter(model_pool,allow_download=ALLOW_MODEL_DOWNLOAD)\n'
        "print('Dienste vorbereitet. Nur das jeweils benötigte große Modell wird geladen.')\n")
    add('code', 'from src.face_actions.http_service import start_service as start_qwen\n'
        'from src.appearance.gpu_service import start_service as start_sdxl\n'
        "old_worker = globals().get('gpu_worker')\n"
        "if old_worker is not None and old_worker.active is not None:\n    raise RuntimeError('Laufenden Bildauftrag zuerst abwarten.')\n"
        "for name in ('action_service', 'gpu_server'):\n"
        "    old = globals().get(name)\n"
        '    if old is not None:\n        old.shutdown(); old.server_close()\n'
        'if old_worker is not None:\n    old_worker.close()\n'
        'action_service, action_code = start_qwen(engine)\n'
        "gpu_server, gpu_worker, gpu_code = start_sdxl(gpu_inpainter, Path('/content/integrated_gpu_jobs'))\n"
        "print('Beide Dienste bereit. Jetzt die Verbindungen erstellen.')\n")
    add('code', 'from src.appearance.gpu_tunnel import start_tunnel\n'
        "for name in ('action_tunnel', 'gpu_tunnel'):\n"
        "    old = globals().get(name)\n"
        '    if old is not None:\n        old.stop()\n'
        "action_tunnel = start_tunnel(action_service.server_port, Path('/content/integrated_qwen_tunnel'))\n"
        "print('TEXTMODELL · Dienst-Adresse:', action_tunnel.url, flush=True)\n"
        "print('TEXTMODELL · Verbindungscode:', action_code, flush=True)\n"
        "gpu_tunnel = start_tunnel(gpu_server.server_port, Path('/content/integrated_sdxl_tunnel'))\n"
        "print('BILDMODELL · Dienst-Adresse:', gpu_tunnel.url, flush=True)\n"
        "print('BILDMODELL · Verbindungscode:', gpu_code, flush=True)\n")
    add('markdown', '## Jetzt im lokalen Browser weiterarbeiten\n\n'
        'Öffne **http://localhost:8766**, klicke **Colab verbinden** und trage beide '
        'Verbindungen ein. Bild auswählen und den Wunsch beschreiben. Die direkte '
        'Auswahl für Geometrie/Farbe funktioniert auch ohne Textmodell. '
        'Text bleibt beim Qwen-Dienst; Bild und geprüfte Maske werden nur für '
        'Inpainting an den Bilddienst übertragen. Verbindungscodes nicht weitergeben.\n\n'
        'Erneutes Ausführen der Modellzelle verwendet passende geladene Gewichte '
        'weiter. Ein Laufzeitneustart erfordert neue Verbindungen. '
        'Der vollständige GPU-/Tunnel-Lauf ist noch nicht neu geprüft. '
        'Die ältere reine Notebookoberfläche bleibt in `integrated_colab_ui.ipynb` erhalten.')
    return dict(base, cells=cells, metadata=dict(base['metadata'], colab=dict(name='integrated_prototype.ipynb')))


if __name__ == '__main__':
    main()
