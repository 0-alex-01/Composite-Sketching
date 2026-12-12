"""Generate one self-contained notebook for the actual browser studio in Colab."""
import base64
import hashlib
import json
from pathlib import Path
import tomllib

from .prepare_colab import ROOT, bundle


def build_notebook():
    cells = []

    def add(kind, text):
        cell = dict(cell_type=kind, metadata={}, source=text.splitlines(keepends=True))
        if kind == 'code':
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)

    add('markdown', '# Composite-Sketching: kompletter Browserablauf in Colab\n\n'
        'Dies ist der Einstieg für den vollständigen Modelltest ohne Installation auf deinem Laptop. '
        'Die echte HTML-Browseroberfläche läuft in dieser Laufzeit: deutsche Suche, fünf Startbilder, '
        'Dialog, Geometrie, Farbänderungen, drei/fünf SDXL-Varianten und Export. '
        'Qwen, Retrieval und SDXL werden exklusiv geladen; beim Wechsel werden Gewichte aus dem Cache neu geladen. '
        'Der Quellcode ist eingebettet, Bilder und Gewichte sind es nicht.\n\n'
        '**Zuerst:** GPU und Python 3.12 wählen (Laufzeitversion 2026.07). Dann die Einstellungen unten '
        'anpassen und Zellen von oben nach unten ausführen. Große Downloads sind standardmäßig aus. '
        'Bei erstmaliger Einrichtung ALLOW_MODEL_DOWNLOAD bewusst einschalten. Eine neue Colab-Inferenz '
        'ist noch nicht nachgewiesen; das Notebook und seine Quellpakete sind lokal prüfbar. '
        '[Offizielle Laufzeitinformationen](https://research.google.com/colaboratory/runtime-version-faq.html).')
    add('code', "# Nur diese Einstellungen müssen normalerweise angepasst werden.\n"
        "USE_DRIVE=True\n"
        "PROJECT_FOLDER='/content/drive/MyDrive/Composite-Sketching'\n"
        "DATA_SUBFOLDER='daten'  # enthält 05000/, 06000/, ...\n"
        "MODEL_CACHE_ROOT='/content/model-cache'  # oder vorhandener privater Drive-Modellcache mit genügend Platz\n"
        "ALLOW_MODEL_DOWNLOAD=False\n"
        "USE_QWEN=True  # False: lokale regelbasierte deutsche Grundsteuerung\n"
        "QWEN_PROFILE='qwen3-14b'  # alternativ qwen3-4b oder qwen2.5-1.5b\n"
        "RETRIEVAL_MODEL='siglip2'  # alternativ hf-clip\n"
        "PREPARE_IMAGES=True\nBUILD_EMBEDDINGS=True\n"
        "# 8 zum ersten Prüflauf, danach None für den ganzen Bestand.\n"
        "IMPORT_LIMIT=None\n")
    lock = tomllib.loads((ROOT/'uv.lock').read_text(encoding='utf-8'))
    versions = {p['name']:p['version'] for p in lock['package']}
    facer = next(p['source']['git'] for p in lock['package'] if p['name']=='pyfacer')
    url, commit = facer.split('#')
    from src.llm_edit.colab_runtime import PACKAGES
    packages = [*[package for package in PACKAGES if not package.startswith('transformers==')],
                f'transformers=={versions["transformers"]}', f'pillow=={versions["pillow"]}',
                f'diffusers=={versions["diffusers"]}', 'mediapipe==1.2.3',
                'numpy', 'scipy', 'matplotlib', 'sentencepiece', 'safetensors',
                'ultralytics==8.3.235', f'pyfacer @ git+{url.split("?")[0]}@{commit}']
    add('code', 'import sys,subprocess,os\nfrom pathlib import Path\n'
        "if sys.version_info[:2] != (3,12):\n"
        "    raise RuntimeError('Python 3.12 erwartet. In Laufzeit → Laufzeittyp ändern die Laufzeitversion 2026.07 wählen.')\n"
        "if USE_DRIVE:\n"
        "    from google.colab import drive\n"
        "    try: drive.mount('/content/drive')\n"
        "    except Exception as error:\n"
        "        raise RuntimeError('Google Drive konnte nicht angemeldet werden. Bei credential propagation: Notebook direkt in colab.research.google.com öffnen und Anmeldung prüfen. Für einen Test ohne Drive USE_DRIVE=False setzen, diese Zelle erneut ausführen und danach die Bild-Uploadzelle nutzen. Es wurden noch keine Projektpakete oder Modellgewichte installiert.') from error\n"
        "HOME=Path(PROJECT_FOLDER if USE_DRIVE else '/content/composite-private')\n"
        "DATA_ROOT=HOME/DATA_SUBFOLDER\nCACHE=HOME/'cache'\nCACHE.mkdir(parents=True,exist_ok=True)\n"
        "# Vor jedem HF-/Torch-Import setzen; bei nachträglicher Änderung Laufzeit neu starten.\n"
        "if 'huggingface_hub.constants' in sys.modules or 'torch' in sys.modules:\n"
        "    raise RuntimeError('HF/Torch bereits importiert. Laufzeit neu starten, damit die Cachepfade sicher gelten.')\n"
        "MODEL_CACHE=Path(MODEL_CACHE_ROOT);MODEL_CACHE.mkdir(parents=True,exist_ok=True)\n"
        "os.environ['HF_HOME']=str(MODEL_CACHE/'huggingface')\n"
        "os.environ['TORCH_HOME']=str(MODEL_CACHE/'torch')\n"
        "os.environ['COMPOSITE_BEARD_MODEL']=str(CACHE/'beard-segmentation/beard-hair-yolov8l.pt')\n"
        f'PACKAGES={packages!r}\n'
        "install=subprocess.run([sys.executable,'-m','pip','install',*PACKAGES],capture_output=True,text=True)\n"
        "if install.returncode: raise RuntimeError((install.stdout+'\\n'+install.stderr)[-12000:])\n"
        "print('Pakete installiert. Falls Colab einen Neustart fordert: neu starten, dann ab dieser Zelle fortsetzen.')\n")
    add('markdown', '## Optional: Testbilder ohne Google Drive\n\n'
        'Wenn USE_DRIVE=False gesetzt ist, kannst du hier einige PNG-/JPEG-/WebP-Bilder direkt '
        'von deinem Rechner auswählen. Für den ersten Ablauf genügen beispielsweise acht Bilder. '
        'Bereits vorhandene Bilder werden bei erneuter Ausführung verwendet. Bei USE_DRIVE=True '
        'überspringt die Zelle den Upload. Ohne Drive verschwinden Daten und Ergebnisse beim '
        'Zurücksetzen der Laufzeit; Sitzung und Resultate vorher herunterladen.')
    add('code', "if not USE_DRIVE:\n"
        "    DATA_ROOT.mkdir(parents=True,exist_ok=True)\n"
        "    extensions={'.png','.jpg','.jpeg','.webp'}\n"
        "    if not any(path.is_file() and path.suffix.lower() in extensions for path in DATA_ROOT.rglob('*')):\n"
        "        from google.colab import files\n"
        "        uploaded=files.upload(target_dir=str(DATA_ROOT))\n"
        "        del uploaded  # Bildbytes nicht zusätzlich im Notebook-RAM behalten\n"
        "    print('Temporärer Bildbestand:',DATA_ROOT)\n"
        "else: print('Drive-Modus: Bildbestand wird aus DATA_ROOT gelesen.')\n")
    data = bundle()
    sha = hashlib.sha256(data).hexdigest()
    add('code', 'import base64,hashlib,io,json,zipfile\n'
        f'SOURCE=base64.b64decode({base64.b64encode(data).decode()!r})\nSNAPSHOT_SHA256={sha!r}\n'
        'assert hashlib.sha256(SOURCE).hexdigest()==SNAPSHOT_SHA256\n'
        "PROJECT=Path('/content/composite-final')/SNAPSHOT_SHA256[:12]\nPROJECT.mkdir(parents=True,exist_ok=True)\n"
        'with zipfile.ZipFile(io.BytesIO(SOURCE)) as archive: archive.extractall(PROJECT)\n'
        "for name,expected in json.loads((PROJECT/'manifest.json').read_text()).items():\n"
        '    assert hashlib.sha256((PROJECT/name).read_bytes()).hexdigest()==expected,name\n'
        "loaded=sys.modules.get('src')\n"
        "if loaded is not None and Path(getattr(loaded,'__file__','')).resolve()!=(PROJECT/'src/__init__.py').resolve():\n"
        "    raise RuntimeError('Andere Projektversion bereits importiert. Frische Laufzeit starten und dieses Notebook erneut ausführen.')\n"
        'sys.path.insert(0,str(PROJECT));os.chdir(PROJECT)\n'
        'from src.integrated_prototype.colab_preflight import inspect\n'
        "hardware=inspect(CACHE/'colab-preflight.json')\n"
        "if not hardware['cuda']: raise RuntimeError('Bitte eine GPU-Laufzeit verbinden.')\n"
        "assert DATA_ROOT.is_dir(),f'FFHQ-Ordner fehlt: {DATA_ROOT}'\n"
        "from src.landmarks.model import download_model\ndownload_model()  # kleines fest geprüftes Landmarkenmodell\n")
    add('markdown', '## Bilder und Suchindex\n\n'
        'Unveränderte Bilder und Vektoren werden wiederverwendet. Der Cache ist an den Datenroot gebunden. '
        'Bei einem ersten kleinen Test IMPORT_LIMIT=8 wählen; später auf None setzen und beide Zellen '
        'erneut ausführen. Qualitätspräferenzen führen zu review; solche Bilder können über overrides.csv '
        'manuell freigegeben werden. Für Sonnenbrillen/Masken bleibt eine Sichtkontrolle erforderlich.')
    add('code', 'from src.data_pipeline.prepare import prepare,load_manifest\n'
        "PREPARED=CACHE/'ffhq';INDEX=CACHE/'ffhq-index'\n"
        'if PREPARE_IMAGES: prepare(DATA_ROOT,PREPARED,limit=IMPORT_LIMIT)\n'
        "manifest=load_manifest(PREPARED)\nprint(manifest['statistics'])\n"
        'if BUILD_EMBEDDINGS:\n'
        '    from src.data_pipeline.embeddings import HFEncoder,build_index\n'
        '    encoder=HFEncoder(RETRIEVAL_MODEL,allow_download=ALLOW_MODEL_DOWNLOAD)\n'
        '    try: build_index(PREPARED,INDEX,encoder,batch_size=4)\n'
        '    finally:\n'
        '        del encoder\n'
        '        from src.integrated_prototype.model_pool import reclaim\n'
        '        reclaim()\n')
    add('markdown', '## Echtes Studio öffnen\n\n'
        'Es werden keine öffentlichen Tunnel benötigt. Der Link nutzt den privaten Colab-Kernelproxy '
        'deiner Sitzung. Das Studio erscheint direkt unter der Zelle in einem großen Iframe. '
        'Ein separates Proxyfenster wird wegen aktueller Browser-Speicherpartitionierung nicht vorausgesetzt. '
        'Bei verlorenem Laufzeitstatus diese Zelle neu ausführen. Bei einer erneuten Ausführung bleibt dieselbe Sitzung '
        'erhalten. Vor dem Beenden **Sitzung als ZIP speichern**. Der erste Modellwechsel kann dauern.')
    add('code', 'import threading\nfrom urllib.parse import urlsplit\n'
        'from google.colab import output\n'
        'from src.integrated_prototype.model_pool import ModelPool,ManagedActions,ManagedInpainter,managed_starting_faces\n'
        'from src.integrated_prototype.colab_runtime import CachedLandmarks\n'
        'from src.integrated_prototype.session import IntegratedSession,ExistingTools\n'
        'from src.integrated_prototype.browser import BrowserWorkbench,create_server\n'
        "if 'studio' not in globals():\n"
        '    model_pool=ModelPool()\n'
        '    detect=CachedLandmarks()\n'
        '    tools=ExistingTools(detect=detect,inpainter=ManagedInpainter(model_pool,allow_download=ALLOW_MODEL_DOWNLOAD))\n'
        '    engine=ManagedActions(model_pool,allow_download=ALLOW_MODEL_DOWNLOAD,model_profile=QWEN_PROFILE) if USE_QWEN else None\n'
        "    session=IntegratedSession(CACHE/'sessions',engine=engine,tools=tools)\n"
        '    gallery=managed_starting_faces(model_pool,PREPARED,INDEX)\n'
        "    studio=BrowserWorkbench(session=session,starting_faces=gallery,execution_location='colab')\n"
        "if 'studio_server' in globals():\n    studio_server.shutdown();studio_server.server_close()\n"
        'PORT=8766\n'
        "studio_url=output.eval_js(f'google.colab.kernel.proxyPort({PORT})')\n"
        "origin=urlsplit(studio_url);trusted_origin=origin.scheme+'://'+origin.netloc\n"
        'studio_server=create_server(studio,PORT,trusted_origins=(trusted_origin,))\n'
        'threading.Thread(target=studio_server.serve_forever,daemon=True).start()\n'
        'output.serve_kernel_port_as_iframe(PORT,height=1050)\n')
    add('markdown', '## Ergebnisse sichern und Diagnose\n\n'
        'Die folgende Zelle sichert zusätzlich die aktive Sitzung und die Modellwechsel. '
        'Die Startbilder und Gewichte bleiben im privaten Cache. Bei OOM: laufenden Auftrag abwarten, '
        'model_pool.close() ausführen und erneut versuchen; gegebenenfalls größere GPU verwenden. '
        'Bei Qwen unterhalb der vorhandenen VRAM-Grenzen USE_QWEN=False nutzen oder eine größere Laufzeit wählen. '
        'Drei/fünf Varianten werden nacheinander erzeugt; Abbrechen wirkt zwischen Varianten. '
        'Falls der Proxy vom Browser blockiert wird, Pop-ups und Cookies für die eigene Colab-Sitzung prüfen.')
    add('code', "if studio.session.history:\n"
        "    saved=CACHE/'gesichter-sitzung.zip';saved.write_bytes(studio.session.export_bundle())\n"
        "    from google.colab import files\n    files.download(str(saved))\n"
        "(CACHE/'model-pool-events.json').write_text(json.dumps(model_pool.events,indent=2))\n"
        "print('Diagnose:',CACHE/'colab-preflight.json')\n")
    return dict(nbformat=4, nbformat_minor=5, cells=cells,
                metadata=dict(accelerator='GPU', kernelspec=dict(name='python3',display_name='Python 3'),language_info=dict(name='python')))


def main():
    target=ROOT/'notebooks/final_workflow_colab.ipynb'
    target.write_text(json.dumps(build_notebook(),ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
    print(target)


if __name__ == '__main__':
    main()
