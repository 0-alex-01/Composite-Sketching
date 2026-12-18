"""Generate one self-contained notebook for the actual browser studio in Colab."""
import base64
import hashlib
import json
from pathlib import Path
import tomllib

from .prepare_colab import ROOT, bundle


def environment_cell(packages, smoke=None):
    bootstrap=(ROOT/'src/integrated_prototype/colab_setup.py').read_text(encoding='utf-8')
    return ('import sys,os,signal\nfrom pathlib import Path\n'
        "if sys.version_info[:2] != (3,12):\n"
        "    raise RuntimeError('Python 3.12 erwartet: Laufzeittyp ändern > Laufzeitversion 2026.07 > GPU.')\n"
        f'_bootstrap={{}}\nexec({bootstrap!r},_bootstrap)\n'
        f'PACKAGES={packages!r}\n'
        f'SMOKE_TEST={smoke!r}\n'
        "_options={} if SMOKE_TEST is None else {'smoke':SMOKE_TEST}\n"
        "_environment=_bootstrap['install_environment'](PACKAGES,'/content/composite-setup',**_options)\n"
        "if _environment['restart']:\n"
        "    print('Installation und Importprüfung erfolgreich. Die Python-Sitzung wird EINMAL automatisch neu gestartet. Nach Wiederverbindung: Alle ausführen. Bilder auf Platte bleiben erhalten; die Installation wird nicht wiederholt.',flush=True)\n"
        "    os.kill(os.getpid(),signal.SIGKILL)\n"
        "print('Umgebung geprüft; vorhandene Installation wird wiederverwendet.')\n")


def storage_cell():
    return ("# Speicherorte einrichten; erst nach abgeschlossener Paketinstallation.\n"
        "if USE_DRIVE:\n"
        "    from google.colab import drive\n"
        "    try: drive.mount('/content/drive')\n"
        "    except Exception as error:\n"
        "        raise RuntimeError('Google-Drive-Anmeldung fehlgeschlagen (credential propagation). Notebook direkt in colab.research.google.com öffnen und Google-Anmeldung prüfen. Kein stiller Wechsel des Datenbestands. Alternativ USE_DRIVE=False: vollständigen Bildbestand über den Colab-Dateibrowser nach /content/composite-private/daten hochladen.') from error\n"
        "if not USE_DRIVE and Path(MODEL_CACHE_ROOT).is_relative_to('/content/drive'):\n"
        "    raise RuntimeError('Modellcache auf Drive erfordert USE_DRIVE=True; sonst einen Pfad unter /content verwenden.')\n"
        "_bootstrap['configure_caches'](MODEL_CACHE_ROOT)\n"
        "HOME=Path(PROJECT_FOLDER if USE_DRIVE else '/content/composite-private')\n"
        "SOURCE_DATA_ROOT=Path(IMAGE_FOLDER).expanduser() if USE_DRIVE and globals().get('IMAGE_FOLDER') else HOME/DATA_SUBFOLDER\n"
        "CACHE=HOME/'cache';CACHE.mkdir(parents=True,exist_ok=True)\n"
        "os.environ['COMPOSITE_BEARD_MODEL']=str(CACHE/'beard-segmentation/beard-hair-yolov8l.pt')\n"
        "print('Originalbilder:',SOURCE_DATA_ROOT,'\\nDauerhafte Ergebnisse:',CACHE,'\\nModellcache:',MODEL_CACHE_ROOT)\n")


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
        'PRELOAD_MODELS=True lädt Qwen und SDXL vor dem Studio dauerhaft in den GPU-Speicher; '
        'dafür muss genügend VRAM verfügbar sein. False verwendet den bisherigen exklusiven Modellwechsel. '
        'Der Quellcode ist eingebettet, Bilder und Gewichte sind es nicht.\n\n'
        '**Zuerst:** GPU und Python 3.12 wählen (Laufzeitversion 2026.07). Dann die Einstellungen unten '
        'anpassen und Zellen von oben nach unten ausführen. Bei der Ersteinrichtung startet die Python-Sitzung '
        'nach erfolgreicher Installation einmal automatisch neu. Nach Wiederverbindung **Alle ausführen** wählen; '
        'die geprüfte Installation wird wiederverwendet. Große Downloads sind standardmäßig aus. '
        'Bei erstmaliger Einrichtung ALLOW_MODEL_DOWNLOAD bewusst einschalten. Eine neue Colab-Inferenz '
        'ist noch nicht nachgewiesen; das Notebook und seine Quellpakete sind lokal prüfbar. '
        '[Offizielle Laufzeitinformationen](https://research.google.com/colaboratory/runtime-version-faq.html).')
    add('code', "# Nur diese Einstellungen müssen normalerweise angepasst werden.\n"
        "USE_DRIVE=True\n"
        "PROJECT_FOLDER='/content/drive/MyDrive/Composite-Sketching'\n"
        "IMAGE_FOLDER='/content/drive/MyDrive/daten'  # vollständiger Pfad zum vorhandenen Bildbestand; unabhängig vom Projektordner\n"
        "DATA_SUBFOLDER='daten'  # enthält 05000/, 06000/, ...\n"
        "MODEL_CACHE_ROOT='/content/model-cache'  # oder vorhandener privater Drive-Modellcache mit genügend Platz\n"
        "ALLOW_MODEL_DOWNLOAD=False\n"
        "USE_QWEN=True  # False: lokale regelbasierte deutsche Grundsteuerung\n"
        "PRELOAD_MODELS=True  # Qwen und SDXL vor dem Studio laden und im GPU-Speicher behalten\n"
        "QWEN_PROFILE='qwen3-14b'  # alternativ qwen3-4b oder qwen2.5-1.5b\n"
        "RETRIEVAL_MODEL='siglip2'  # alternativ hf-clip\n"
        "STAGE_IMAGES=True  # vollständige Arbeitskopie; Originale bleiben in Drive\n"
        "EMBEDDING_BATCH_SIZE=4  # pro GPU-Schritt, KEIN Bildlimit\n"
        "FILTER_WORKERS='auto'  # CPU/RAM-begrenzte parallele Bildprüfung\n"
        "FILTER_BATCH_SIZE=32\nFILTER_CHECKPOINT_EVERY=100\n"
        "PREPARE_IMAGES=True\nBUILD_EMBEDDINGS=True\n"
        "# None = vollständiger Bestand, einschließlich aller Teilordner.\n"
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
    add('code',environment_cell(packages))
    add('markdown','## Bilder: Google Drive als dauerhafter Bestand\n\n'
        '**IMAGE_FOLDER auf den tatsächlichen vollständigen Bildpfad setzen**, z.B. '
        '/content/drive/MyDrive/daten oder /content/drive/MyDrive/data. '
        'Der Bestand darf außerhalb des Projektordners liegen und muss nicht verschoben werden. '
        'Neue FFHQ-Teilordner später im selben Bildroot danebenlegen. '
        'STAGE_IMAGES=True erstellt eine vollständige temporäre Arbeitskopie auf schneller Colab-Platte. '
        'Die Originale bleiben unverändert in Drive; Filter, Vektoren und Ergebnisse werden unter cache/ gesichert. '
        'Modellgewichte liegen separat im temporären MODEL_CACHE_ROOT. Kein Bildlimit.\n\n'
        'Ohne Drive: USE_DRIVE=False und den gesamten Bestand über den Colab-Dateibrowser nach '
        '/content/composite-private/daten/ hochladen. Der folgende Dateidialog ist eine weitere Möglichkeit. '
        'Ohne Drive müssen Ergebnisse vor dem Ende der Laufzeit heruntergeladen werden.')
    add('code',storage_cell())
    add('code', "if not USE_DRIVE:\n"
        "    SOURCE_DATA_ROOT.mkdir(parents=True,exist_ok=True)\n"
        "    extensions={'.png','.jpg','.jpeg','.webp','.bmp','.tif','.tiff'}\n"
        "    if not any(path.is_file() and path.suffix.lower() in extensions for path in SOURCE_DATA_ROOT.rglob('*')):\n"
        "        from google.colab import files\n"
        "        uploaded=files.upload(target_dir=str(SOURCE_DATA_ROOT))\n"
        "        del uploaded\n"
        "    print('Temporärer Bildbestand:',SOURCE_DATA_ROOT)\n"
        "else: print('Drive-Modus: vollständiger Bestand aus',SOURCE_DATA_ROOT)\n")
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
        'from src.integrated_prototype.colab_data import image_files,stage_images,staging_root\n'
        'DATA_ROOT=SOURCE_DATA_ROOT\n'
        'if STAGE_IMAGES:\n'
        '    DATA_ROOT=staging_root(SOURCE_DATA_ROOT)\n'
        '    staging=stage_images(SOURCE_DATA_ROOT,DATA_ROOT)\n'
        'else: staging=dict(discovered=len(image_files(DATA_ROOT)),root=str(DATA_ROOT))\n'
        "if not staging['discovered']:raise RuntimeError(f'Keine Bilder in {SOURCE_DATA_ROOT}. FFHQ-Teilordner dorthin hochladen.')\n"
        "print('Gefundene Bilder:',staging['discovered'],'| Importlimit:',IMPORT_LIMIT,'| Batchgröße:',EMBEDDING_BATCH_SIZE)\n"
        "from src.landmarks.model import download_model\ndownload_model()  # kleines fest geprüftes Landmarkenmodell\n")
    add('markdown', '## Bilder und Suchindex\n\n'
        'Unveränderte Bilder und Vektoren werden wiederverwendet. Der Cache ist an den Datenroot gebunden. '
        'Passende bestehende Caches bleiben erhalten; für andere Bildpfade werden automatisch getrennte '
        'Filter- und Indexordner gewählt und unten angezeigt. Auch der Wechsel zwischen Drive und '
        'lokaler Arbeitskopie verwendet getrennte Caches; beim ersten Wechsel wird neu verarbeitet. '
        '**IMPORT_LIMIT=None verarbeitet den vollständigen Bestand.** Die Batchgröße begrenzt nur '
        'den gleichzeitigen GPU-Speicher. Neue Teilordner hinzufügen und ab der Quellcode-/Datenzelle '
        'erneut ausführen. Qualitätspräferenzen führen zu review; solche Bilder können über overrides.csv '
        'manuell freigegeben werden. Für Sonnenbrillen/Masken bleibt eine Sichtkontrolle erforderlich.')
    add('code', 'from src.data_pipeline.prepare import prepare,load_manifest,cache_paths\n'
        'PREPARED,INDEX=cache_paths(DATA_ROOT,CACHE)\n'
        "print('Bildordner:',DATA_ROOT,'\\nFiltercache:',PREPARED,'\\nSuchindex:',INDEX)\n"
        'if PREPARE_IMAGES: prepare(DATA_ROOT,PREPARED,limit=IMPORT_LIMIT,workers=FILTER_WORKERS,\n'
        '    batch_size=FILTER_BATCH_SIZE,checkpoint_every=FILTER_CHECKPOINT_EVERY)\n'
        "manifest=load_manifest(PREPARED)\n"
        "if Path(manifest['root']).resolve()!=Path(DATA_ROOT).resolve():raise RuntimeError('Filtercache gehört zu einem anderen Bildordner; PREPARE_IMAGES=True setzen und diese Zelle erneut ausführen.')\n"
        "print(manifest['statistics'])\n"
        "accepted=sum(row['status']=='accepted' for row in manifest['images'])\n"
        "print('Importiert:',len(manifest['images']),'| für Embeddings freigegeben:',accepted,'| Teilimport:',manifest['partial'])\n"
        "if not accepted:raise RuntimeError(f'Keine freigegebenen Bilder. Kontaktbögen und review.csv unter {PREPARED} prüfen; sichere Fälle in overrides.csv freigeben, danach diese Zelle erneut ausführen.')\n")
    add('code', '# Alle akzeptierten Bilder einbetten; Batchgröße ist kein Bestandslimit.\n'
        'if BUILD_EMBEDDINGS:\n'
        '    from src.data_pipeline.embeddings import HFEncoder,build_index\n'
        '    encoder=HFEncoder(RETRIEVAL_MODEL,allow_download=ALLOW_MODEL_DOWNLOAD)\n'
        '    try:\n'
        '        index=build_index(PREPARED,INDEX,encoder,batch_size=EMBEDDING_BATCH_SIZE)\n'
        "        print('Bilder im Suchindex:',index['statistics']['count'],'| neu eingebettet:',index['statistics']['encoded'],'| wiederverwendet:',index['statistics']['cache_hits'])\n"
        '    finally:\n'
        '        del encoder\n'
        '        from src.integrated_prototype.model_pool import reclaim\n'
        '        reclaim()\n'
        'else:\n'
        '    from src.data_pipeline.embeddings import SearchIndex\n'
        '    existing=SearchIndex(INDEX)\n'
        "    if existing.index['dataset_fingerprint']!=manifest['fingerprint'] or Path(existing.index['root']).resolve()!=Path(manifest['root']).resolve():raise RuntimeError('Index veraltet: BUILD_EMBEDDINGS=True setzen und diese Zelle erneut ausführen.')\n"
        "    print('Vorhandener Suchindex:',len(existing.ids),'Bilder')\n"
        '    del existing\n')
    add('markdown', '## Echtes Studio öffnen\n\n'
        'Es werden keine öffentlichen Tunnel benötigt. Der Link nutzt den privaten Colab-Kernelproxy '
        'deiner Sitzung. Das Studio erscheint direkt unter der Zelle in einem großen Iframe. '
        'Ein separates Proxyfenster wird wegen aktueller Browser-Speicherpartitionierung nicht vorausgesetzt. '
        'Bei verlorenem Laufzeitstatus diese Zelle neu ausführen. Bei einer erneuten Ausführung bleibt dieselbe Sitzung '
        'erhalten. Vor dem Beenden **Sitzung als ZIP speichern**. Der erste Modellwechsel kann dauern.')
    add('code', 'import threading\nfrom urllib.parse import urlsplit\n'
        'from google.colab import output\n'
        'from src.integrated_prototype.model_pool import ModelPool,ManagedActions,ManagedInpainter,managed_starting_faces,preload_models\n'
        'from src.integrated_prototype.colab_runtime import CachedLandmarks\n'
        'from src.integrated_prototype.session import IntegratedSession,ExistingTools\n'
        'from src.integrated_prototype.browser import BrowserWorkbench,create_server\n'
        "if 'studio' not in globals():\n"
        '    model_pool=ModelPool(retain=PRELOAD_MODELS)\n'
        '    detect=CachedLandmarks()\n'
        '    tools=ExistingTools(detect=detect,inpainter=ManagedInpainter(model_pool,allow_download=ALLOW_MODEL_DOWNLOAD))\n'
        '    engine=ManagedActions(model_pool,allow_download=ALLOW_MODEL_DOWNLOAD,model_profile=QWEN_PROFILE) if USE_QWEN else None\n'
        '    if PRELOAD_MODELS:preload_models(model_pool,engine,tools.inpainter)\n'
        "    session=IntegratedSession(CACHE/'sessions',engine=engine,tools=tools)\n"
        '    gallery=managed_starting_faces(model_pool,PREPARED,INDEX)\n'
        "    studio=BrowserWorkbench(session=session,starting_faces=gallery,execution_location='colab')\n"
        "if 'studio_server' in globals():\n    studio_server.shutdown();studio_server.server_close()\n"
        'PORT=8766\n'
        "studio_url=output.eval_js(f'google.colab.kernel.proxyPort({PORT})')\n"
        "origin=urlsplit(studio_url);trusted_origin=origin.scheme+'://'+origin.netloc\n"
        'import secrets\n'
        'from IPython.display import display,IFrame\n'
        'studio_key=secrets.token_urlsafe(32)\n'
        'studio_server=create_server(studio,PORT,trusted_origins=(trusted_origin,),proxy_token=studio_key)\n'
        'threading.Thread(target=studio_server.serve_forever,daemon=True).start()\n'
        "studio_entry=studio_url.rstrip('/')+'/?studio_key='+studio_key\n"
        "print('Studio wird direkt unten angezeigt. Qwen und SDXL laufen in dieser Colab-Sitzung; keine separate Verbindung erforderlich.')\n"
        "print('Sprachmodell und Prompt:',json.dumps(studio.session.engine.metadata,ensure_ascii=False) if studio.session.engine else 'lokale Regeln; Qwen ausgeschaltet')\n"
        'display(IFrame(studio_entry,width="100%",height=1050))\n')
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
