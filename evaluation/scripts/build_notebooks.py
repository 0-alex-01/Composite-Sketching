"""Generate Colab notebooks with frozen source/data, never images or weights."""
import base64
import hashlib
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
import sys
import tomllib

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from src.integrated_prototype.prepare_colab import bundle

QWEN_SINGLE_NOTEBOOKS={
    'qwen2.5-1.5b':'qwen25_1_5b_colab.ipynb',
    'qwen3-4b':'qwen3_4b_colab.ipynb',
    'qwen3-14b':'qwen3_14b_colab.ipynb',
}


def snapshot():
    with ZipFile(BytesIO(bundle())) as archive:files={name:archive.read(name) for name in archive.namelist() if name!='manifest.json'}
    for folder in ('scripts','datasets','configs'):
        for path in (ROOT/'evaluation'/folder).glob('*'):
            if path.suffix in ('.py','.json'):files[path.relative_to(ROOT).as_posix()]=path.read_bytes()
    files['evaluation/config.json']=(ROOT/'evaluation/config.json').read_bytes()
    files['manifest.json']=json.dumps({name:hashlib.sha256(data).hexdigest() for name,data in files.items()},sort_keys=True).encode()
    stream=BytesIO()
    with ZipFile(stream,'w',ZIP_DEFLATED) as archive:
        for name,data in sorted(files.items()):
            info=ZipInfo(name,date_time=(1980,1,1,0,0,0));info.compress_type=ZIP_DEFLATED;archive.writestr(info,data)
    return stream.getvalue()


def build(kind,*,model_profile=None):
    if model_profile is not None and (kind!='qwen' or model_profile not in QWEN_SINGLE_NOTEBOOKS):
        raise ValueError('Ein einzelnes Modellprofil ist nur für die drei Qwen-Notebooks verfügbar.')
    if kind in ('retrieval','retrieval_legacy'):
        return build_retrieval(kind=='retrieval_legacy')
    if kind=='methods':
        from evaluation.scripts.method_notebooks import build as build_methods
        return build_methods()
    if kind=='qwen':
        from src.llm_edit.colab_runtime import MODEL_PROFILES
        profiles=[model_profile] if model_profile else list(MODEL_PROFILES)
        title=(MODEL_PROFILES[model_profile]['model'].split('/')[-1] if model_profile else 'Qwen')
    cells=[]
    def add(type_,text):
        cell=dict(cell_type=type_,metadata={},source=text.splitlines(keepends=True))
        if type_=='code':cell.update(execution_count=None,outputs=[])
        cells.append(cell)
    add('markdown',('# '+title+': Sprachtest für das Poster' if kind=='qwen' else '# Bildbearbeitungsverfahren auf drei austauschbaren Gesichtern')+
        '\n\nDieses Notebook enthält ausschließlich Quellcode, Konfiguration und textuelle Testfälle. '
        'GPU-Lauf und Paketinstallation sind noch nicht real in Colab geprüft. Vorhandene Gewichte werden aus Caches genutzt. '
        +('Fehlende Gewichte werden bei ALLOW_MODEL_DOWNLOAD=True im lokalen Colab-Cache gespeichert; Ergebnisse bleiben auf Drive. ' if kind=='qwen' else 'Große Downloads bleiben standardmäßig ausgeschaltet. ')+
        'Keine Bilder werden veröffentlicht. '
        'Rohantworten, nicht ausgeführte Versuche und Messwerte werden getrennt gespeichert.')
    if kind=='qwen':
        selection=(f'Dieses Notebook lädt ausschließlich **{title}** und prüft dieselben **116 Fallinstanzen** '
            if model_profile else 'Standardmäßig werden alle drei Modelle nacheinander mit denselben **116 Fallinstanzen** geprüft ')
        add('markdown','## Poster-Test ausführen\n\n'
            'Drive-Pfade prüfen, eine Python-3.12-GPU-Laufzeit wählen und **alle Zellen ausführen**. '
            'Nach einem Codeupdate genügt ein Python-Sitzungsneustart; die VM nicht löschen, damit lokale Gewichte erhalten bleiben. '
            +selection+
            '(74 + 20 + 22; 115 unterschiedliche Modellrequests). Große Gewichte liegen standardmäßig unter '
            '`/content/model-cache`, nur Ergebnisse auf Drive. Der lokale Gewichtscache verschwindet beim Zurücksetzen '
            'der Laufzeit; ein vorhandener privater Drive-Cache kann bei genügend Platz ausdrücklich gewählt werden. '
            'Fünf Kontrollfälle je Modell laufen vorher und zählen nicht zusätzlich in die Poster-Quote. '
            'Ungültige Modellantworten in den Kontrollen verhindern den vollständigen Test nicht. '
            'CUDA-Speicherfehler oder fehlende Attention-Kernel stoppen dagegen das betroffene Modell sofort. '
            'Ein technischer Abbruch ohne Antwort ist keine 0-%-Qualitätsquote. '
            'Erzeugt werden eine Tabelle, farbige Diagramme auf weißem Hintergrund und ein eigenes Ergebnis-ZIP. '
            'Es handelt sich um bekannte Regressions-/Entwicklungsfälle, nicht um einen unabhängigen Testdatensatz. '
            'Für eine reine Kurzdiagnose stattdessen `RUN_FULL_EVALUATION=False` und ein einzelnes Profil wählen.')
        add('code',"RUN_MODELS=True\nRUN_FULL_EVALUATION=True\n"
            f"MODEL_PROFILES={profiles!r}\n"
            "ALLOW_MODEL_DOWNLOAD=True  # fehlende Gewichte im lokalen Colab-Cache speichern; False = nur Cache\n"
            "USE_DRIVE=True\n"
            "PROJECT_FOLDER='/content/drive/MyDrive/Composite-Sketching/ffhq-shared'\n"
            "MODEL_CACHE_ROOT='/content/model-cache'  # Gewichte lokal; unabhängig vom Ergebnisordner auf Drive\n"
            "RESULTS_ROOT=PROJECT_FOLDER+'/cache/evaluation/qwen'\n"
            "# Ohne Drive: USE_DRIVE=False und RESULTS_ROOT bewusst auf /content/... setzen.\n")
        if model_profile:
            add('markdown','## Getrennte Laufzeiten verwenden\n\n'
                'Die drei Einzelnotebooks nacheinander in jeweils einer eigenen GPU-Laufzeit ausführen. '
                'Wird eine bestehende Laufzeit für ein anderes Modell wiederverwendet, vorher die Python-Sitzung neu starten; '
                'das Öffnen einer anderen Notebookdatei allein gibt keinen belegten GPU-Speicher frei. '
                'Eine eigene neue VM enthält zunächst nur die Gewichte dieses Modells; im selben lokalen Cache bleiben zuvor geladene Gewichte liegen. '
                'Die Ergebnisse liegen unabhängig davon mit eigenen Zeitstempeln auf Drive. '
                'Auch einzeln braucht Qwen3-14B genügend VRAM für seinen vollständigen Prompt. '
                'Für den späteren Vergleich GPU-Typ, Laufzeitversion und die voreingestellten Modell-/Decodierbedingungen gleich halten; '
                'Falllisten und Vertrags-Hashes stehen in jedem ZIP. Die anderen beiden Modelle werden hier nicht geladen.')
        from src.llm_edit.colab_runtime import PACKAGES
        packages=[*PACKAGES,'matplotlib','scipy','pillow']
    else:
        lock=tomllib.loads((ROOT/'uv.lock').read_text(encoding='utf-8'))
        versions={p['name']:p['version'] for p in lock['package']}
        facer=next(p['source']['git'] for p in lock['package'] if p['name']=='pyfacer')
        url,commit=facer.split('#');url=url.split('?')[0]
        packages=[f'transformers=={versions["transformers"]}',f'accelerate=={versions["accelerate"]}',
                  f'diffusers=={versions["diffusers"]}','scipy','matplotlib','pillow','numpy',
                  'mediapipe==1.2.3','sentencepiece',f'pyfacer @ git+{url}@{commit}']
        from src.llm_edit.colab_runtime import PACKAGES
        packages.extend(package for package in PACKAGES if package.startswith(('bitsandbytes==','lm-format-enforcer==','huggingface-hub==','tokenizers==')))
    add('code','import subprocess,sys\n'
        "if sys.version_info[:2] != (3,12): raise RuntimeError('Python 3.12 wählen: Laufzeitversion 2026.07.')\n"
        f'PACKAGES={packages!r}\nsubprocess.run([sys.executable,"-m","pip","install",*PACKAGES],check=True)\n'
        'import torch\nprint(torch.__version__,torch.cuda.is_available())\n'
        'if torch.cuda.is_available(): print(torch.cuda.get_device_name(0),torch.cuda.mem_get_info())\n')
    data=snapshot();sha=hashlib.sha256(data).hexdigest()
    add('code','import base64,hashlib,io,json,sys,zipfile,os\nfrom pathlib import Path\n'
        f'SHA256={sha!r}\nSOURCE=base64.b64decode({base64.b64encode(data).decode()!r})\n'
        'assert hashlib.sha256(SOURCE).hexdigest()==SHA256\n'
        "PROJECT=Path('/content/composite-evaluation')/SHA256[:12]\nPROJECT.mkdir(parents=True,exist_ok=True)\n"
        'with zipfile.ZipFile(io.BytesIO(SOURCE)) as archive: archive.extractall(PROJECT)\n'
        "for name,expected in json.loads((PROJECT/'manifest.json').read_text()).items():\n"
        '    assert hashlib.sha256((PROJECT/name).read_bytes()).hexdigest()==expected,name\n'
        "loaded=sys.modules.get('src')\n"
        "if loaded is not None and Path(getattr(loaded,'__file__','')).resolve()!=(PROJECT/'src/__init__.py').resolve():\n"
        "    raise RuntimeError('Andere Projektversion importiert; Python-Sitzung neu starten und alle Zellen erneut ausführen.')\n"
        'sys.path.insert(0,str(PROJECT));os.chdir(PROJECT)\n')
    if kind=='qwen':
        add('markdown','## Modellinferenz bewusst starten\n\n'
            'Die gewählten Profile verwenden NF4-/FP16-Inferenz und ihre fixierten Checkpoints. '
            'Alle Profile verwenden `sdpa_explicit_kv_v1`: vollständiger Prompt, explizite KV-Kopien und speichersparende CUDA-Kernel. '
            'Ein kleiner Kerneltest läuft vor dem Gewichtsdownload. Die T4-Ausführung des langen Prompts muss noch bestätigt werden. '
            'Die Ausgabegrammatik `coherent-envelope-v1` erzwingt konsistente Kombinationen von Status, Auftrag, Grund und Rückfrage. '
            'Das Modell wählt weiterhin selbst; Sollantworten und strenger Validator bleiben unverändert. '
            'Der bestehende Lader prüft RAM/VRAM/Cache. Für einen fairen Vergleich dieselben Fälle, dieselbe '
            'Prompt-/Schema-Version und dieselben Decodierparameter verwenden. Entwicklungs- und Testfälle separat berichten. '
            'Der Test bewertet Sprache; erfolgreiche JSON-Ausgabe beweist keine visuelle Änderung.')
        add('code',
            "if RUN_MODELS:\n"
            "    if USE_DRIVE:\n"
            "        from google.colab import drive\n"
            "        drive.mount('/content/drive')\n"
            "    elif any(str(p).startswith('/content/drive/') for p in (MODEL_CACHE_ROOT,RESULTS_ROOT)):\n"
            "        raise ValueError('Ohne Drive beide Pfade bewusst auf /content/... setzen.')\n"
            "    print('Ausgewählte Modellprofile:',MODEL_PROFILES)\n"
            "    from src.integrated_prototype.colab_setup import configure_caches\n"
            "    print('Gewichtscache:',configure_caches(MODEL_CACHE_ROOT)['HF_HUB_CACHE'])\n"
            "    from evaluation.scripts.qwen_workflow import run_qwen_test\n"
            "    evaluation=run_qwen_test(PROJECT,RESULTS_ROOT,MODEL_PROFILES,run_full=RUN_FULL_EVALUATION,\n"
            "        allow_download=ALLOW_MODEL_DOWNLOAD,source_sha256=SHA256)\n"
            "else: print('Kein großes Modell geladen. RUN_MODELS bei geeigneter GPU bewusst aktivieren.')\n")
        add('markdown','## Poster-Tabelle, Diagramm und ZIP\n\n'
            'Die letzte Ausgabe nennt getrennt exakt richtige, vertragsgültige, inhaltlich abweichende und fehlgeschlagene '
            'Antworten. `poster/poster-table.csv` enthält alle gewählten Modelle; '
            '`poster/qwen-poster.png`, `.pdf` und `.svg` sind für das Poster gedacht. '
            'Schraffur zeigt ungültige Modellantworten; ein Punktmuster zeigt fehlende Antworten/technische Abbrüche. '
            'Abgebrochene Modelle erhalten keine vollständige Erfolgsquote. '
            '`poster-by-suite.csv` und `poster-by-split.csv` trennen die Testsätze bzw. Regression und Entwicklung. '
            'Ein gültiger, aber inhaltlich falscher Auftrag bleibt ein Fehler. '
            'Das ZIP enthält auch bei Fehlern Rohantworten, Fehlermeldungen, Originalfälle und eingefrorene Regeln. '
            'Bei vollständigen Läufen werden alle drei Testsätze separat verglichen. '
            'Jeder Lauf erhält einen eigenen Zeitstempel; vorherige Ergebnisse bleiben erhalten.')
        add('code',"if RUN_MODELS and 'evaluation' in globals():\n"
            "    from IPython.display import display,Markdown,Image\n"
            "    poster=evaluation.get('poster')\n"
            "    if poster is not None:\n"
            "        display(Markdown((poster/'poster-table.md').read_text(encoding='utf-8')))\n"
            "        if (poster/'qwen-poster.png').is_file(): display(Image(filename=str(poster/'qwen-poster.png')))\n"
            "    from google.colab import files\n"
            "    print('Ergebnisordner:',evaluation['output'])\n"
            "    files.download(str(evaluation['archive']))\n"
            "else: print('Noch kein Modelllauf: RUN_MODELS bewusst einschalten.')\n")
    else:
        add('markdown','## Private Bilder und Methoden\n\n'
            'Binde deinen eigenen Drive-Ordner ein und ändere die drei Bildpfade. '
            'Die Vergleichsauflösung ist einheitlich 512×512; das Studio nutzt weiterhin das vollständige Original. '
            'MaskGAN benötigt deinen vorhandenen Generator unter data/maskgan/checkpoints/label2face_512p/latest_net_G.pth. '
            'FLUX ohne Quantisierung benötigt eine entsprechend große Laufzeit; für kleinere GPUs existieren die '
            'bisherigen quantisierten FLUX-Diagnose-Notebooks. Fehlende Verfahren werden beschriftet statt simuliert.')
        add('code',"from google.colab import drive\ndrive.mount('/content/drive')\n"
            "IMAGE_ROOT=Path('/content/drive/MyDrive/Composite-Sketching/daten/05000')\n"
            "config={'images':[str(IMAGE_ROOT/name) for name in ['05026.png','05000.png','05002.png']]}\n"
            "(PROJECT/'evaluation/config.json').write_text(json.dumps(config))\n"
            "from src.landmarks.model import download_model\ndownload_model()  # kleines MediaPipe-Paket, explizite Provisionierung\n"
            "METHODS=['warp']  # optional maskgan-global, maskgan-local, flux-fill, flux-kontext, sdxl\n"
            "TASKS=['nose_wider','nose_narrower','nose_shorter','lips_fuller','eyes_larger','eye_spacing']\n"
            "MASKGAN_CHECKPOINT=Path('/content/drive/MyDrive/Composite-Sketching/weights/latest_net_G.pth')\n"
            "ALLOW_MODEL_DOWNLOAD=False\n"
            "command=[sys.executable,'evaluation/scripts/method_comparison.py','--methods',*METHODS,'--tasks',*TASKS,'--maskgan-checkpoint',str(MASKGAN_CHECKPOINT)]\n"
            "if ALLOW_MODEL_DOWNLOAD:command.append('--allow-model-download')\n"
            "subprocess.run(command,check=True)\n")
        add('code',"RUN_CONTOUR_CASES=False\n"
            "if RUN_CONTOUR_CASES:\n"
            "    from evaluation.scripts.contour_evaluation import run\n"
            "    run(PROJECT/'evaluation/config.json',PROJECT/'evaluation/results/contours',include_forehead=True)\n")
        add('markdown','## Sequenzen und Referenzfälle\n\n'
            'Die nächsten Zellen sind optional und interaktiv. Für die Sequenzen werden Masken angezeigt '
            'und Varianten von dir gewählt; es gibt keine automatische Auswahl nach einem Zielbild. '
            'Die vier Dialogfolgen sind in evaluation/configs/dialogue_sequences.json austauschbar. '
            'Für Referenzfälle zuerst nur Beschreibung und Kandidaten dokumentieren, dann genau eines '
            'der exportierten Kandidatenbilder im Studio hochladen und menschlich korrigieren. '
            'Anschließend die Sitzungs-ZIP angeben und die Referenzzelle erneut ausführen. '
            'Das Zielbild und nahe dHash-Duplikate sind vor der Suche ausgeschlossen. '
            'Drei Zielgesichter sind eine explorative Fallstudie. Ein unabhängiger Face-Recognition-'
            'Ähnlichkeitswert ist nicht integriert; Landmarken- und Menschenbewertungen bleiben getrennt.')
        add('code',"RUN_SEQUENCE_CASES=False\n"
            "if RUN_SEQUENCE_CASES:\n"
            "    from IPython.display import display\n"
            "    from evaluation.scripts.dialogue_sequences import run\n"
            "    sequences=run(config['images'],PROJECT/'evaluation/configs/dialogue_sequences.json',\n"
            "        PROJECT/'evaluation/results/sequences-interactive',use_qwen=True,\n"
            "        allow_download=ALLOW_MODEL_DOWNLOAD,show=display,variant_count=3)\n")
        add('code',"RUN_REFERENCE_CASE=False\n"
            "REFERENCE=IMAGE_ROOT/'05026.png'  # eines deiner drei selbst gewählten Zielgesichter\n"
            "DESCRIPTION=''  # deine deutsche Beschreibung, ohne Bilder an den Encoder zu geben\n"
            "INDEX=Path('/content/drive/MyDrive/Composite-Sketching/cache/ffhq-index')\n"
            "SESSION_ZIP=None  # später z.B. Path('/content/drive/MyDrive/Composite-Sketching/gesichter-sitzung.zip')\n"
            "if RUN_REFERENCE_CASE:\n"
            "    assert DESCRIPTION.strip(),'Zuerst eine eigene Beschreibung eintragen.'\n"
            "    from evaluation.scripts.reference_evaluation import main as reference_case\n"
            "    command=['--reference',str(REFERENCE),'--description',DESCRIPTION,'--index',str(INDEX),\n"
            "        '--output',str(PROJECT/'evaluation/results/reference'/REFERENCE.stem),'--export-candidates']\n"
            "    if SESSION_ZIP:command+=['--session',str(SESSION_ZIP)]\n"
            "    reference_case(command)\n")
    if kind!='qwen':
        add('code',"import shutil\nfrom google.colab import files\n"
            "RESULTS=PROJECT/'evaluation/results'\n"
            "if RESULTS.exists():\n    archive=shutil.make_archive('/content/composite-evaluation-results','zip',RESULTS)\n    files.download(archive)\n"
            "else: print('Noch keine Modellmessungen vorhanden.')\n")
    metadata=dict(accelerator='GPU',kernelspec=dict(name='python3',display_name='Python 3'),language_info=dict(name='python'))
    if kind=='qwen':metadata['colab']=dict(name=QWEN_SINGLE_NOTEBOOKS[model_profile] if model_profile else 'qwen_comparison_colab.ipynb')
    return dict(nbformat=4,nbformat_minor=5,cells=cells,metadata=metadata)


def main():
    output=ROOT/'evaluation/notebooks';output.mkdir(exist_ok=True)
    for kind in ('qwen','methods','retrieval','retrieval_legacy'):
        path=output/(kind+'_comparison_colab.ipynb');path.write_text(json.dumps(build(kind),ensure_ascii=False,indent=1)+'\n',encoding='utf-8');print(path)
    for profile,name in QWEN_SINGLE_NOTEBOOKS.items():
        path=output/name
        path.write_text(json.dumps(build('qwen',model_profile=profile),ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
        print(path)
    from evaluation.scripts.method_notebooks import NOTEBOOKS,build as build_methods
    for profile,name in NOTEBOOKS.items():
        path=output/name
        path.write_text(json.dumps(build_methods(profile),ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
        print(path)
    path=output/'methods_advanced_colab.ipynb'
    path.write_text(json.dumps(build('methods-advanced'),ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
    print(path)


def build_retrieval(legacy=False):
    from evaluation.scripts.poster_notebook import build_notebook
    return build_notebook(legacy)


def build_retrieval_matrix(legacy=False):
    # FLIP's original transformers 4.40 runtime and SigLIP2's >=4.51 runtime
    # cannot share one installation. Compare identical frozen galleries across
    # two notebooks instead of silently patching a third-party model.
    from src.integrated_prototype.final_colab import environment_cell,storage_cell
    cells=[]
    def add(kind,text):
        cell=dict(cell_type=kind,metadata={},source=text.splitlines(keepends=True))
        if kind=='code':cell.update(execution_count=None,outputs=[])
        cells.append(cell)
    add('markdown', '# Retrievalvergleich: '+('FLIP / FLIP-ITM / FaRL / CLIP' if legacy else 'SigLIP2 / CLIP')+
        '\n\nGleiche feste Bild-IDs je Teilmenge, Q01–Q10 auf Deutsch und Englisch sowie feste '
        'menschliche Übersetzungen. Baseline, Prompt-Ensemble und explizites geometrisches Re-Ranking '
        'werden getrennt gespeichert. Keine Rangmetrik ohne deine Relevanzurteile. '
        'Dieses Notebook hat eine eigene Laufzeit; FLIP benötigt das ältere Transformers 4.40.2, '
        'SigLIP2 >=4.51. Ein Versionswechsel innerhalb einer importierten Laufzeit ist nicht vorgesehen. '
        'Für den ersten Lauf klein anfangen und nur die hier ausgewählten Modelle laden.')
    # Share the restart-safe bootstrap, with imports matching each runtime.
    if legacy:
        packages=[line.strip() for line in (ROOT/'experiments/face_retrieval/requirements-colab.txt').read_text().splitlines()
                  if line.strip() and not line.startswith('#')]+['scipy']
    else:
        versions={p['name']:p['version'] for p in tomllib.loads((ROOT/'uv.lock').read_text(encoding='utf-8'))['package']}
        packages=[f'transformers=={versions["transformers"]}','huggingface-hub==0.36.0','pillow','numpy','scipy','matplotlib','sentencepiece']
    smoke="import torch,torchvision,numpy,scipy,matplotlib\nfrom PIL import Image,ImageFont,ImageDraw\nfrom transformers import AutoModel,AutoTokenizer\nImageDraw.Draw(Image.new('RGB',(16,16))).text((0,0),'Test')\nassert torch.cuda.is_available(),'GPU-Laufzeit verbinden.'\n"
    add('code',"USE_DRIVE=True\nPROJECT_FOLDER='/content/drive/MyDrive/Composite-Sketching'\nIMAGE_FOLDER='/content/drive/MyDrive/daten'  # tatsächlicher Bildpfad, unabhängig vom Projekt\nDATA_SUBFOLDER='daten'\nMODEL_CACHE_ROOT='/content/model-cache'\nALLOW_MODEL_DOWNLOAD=False\n")
    add('code',environment_cell(packages,smoke=smoke))
    add('code',storage_cell())
    data=snapshot();sha=hashlib.sha256(data).hexdigest()
    add('code','import base64,hashlib,io,json,zipfile\n'
        f'SOURCE=base64.b64decode({base64.b64encode(data).decode()!r})\nSOURCE_SHA256={sha!r}\n'
        'assert hashlib.sha256(SOURCE).hexdigest()==SOURCE_SHA256\n'
        "PROJECT=Path('/content/composite-retrieval')/SOURCE_SHA256[:12]\nPROJECT.mkdir(parents=True,exist_ok=True)\n"
        'with zipfile.ZipFile(io.BytesIO(SOURCE)) as archive: archive.extractall(PROJECT)\n'
        "for name,expected in json.loads((PROJECT/'manifest.json').read_text()).items():\n"
        '    assert hashlib.sha256((PROJECT/name).read_bytes()).hexdigest()==expected,name\n'
        "loaded=sys.modules.get('src')\n"
        "if loaded is not None and Path(getattr(loaded,'__file__','')).resolve()!=(PROJECT/'src/__init__.py').resolve():\n"
        "    raise RuntimeError('Andere Projektversion importiert; frische Colab-Laufzeit verwenden.')\n"
        'sys.path.insert(0,str(PROJECT));os.chdir(PROJECT)\n')
    add('code',"# Temporäre vollständige Bildkopie nach neuer Laufzeit wiederherstellen.\n"
        "from src.integrated_prototype.colab_data import stage_images,staging_root\n"
        "from src.data_pipeline.prepare import load_manifest\n"
        "_manifest=load_manifest(CACHE/'ffhq')\n"
        "_root=Path(_manifest['root'])\n"
        "if _root==staging_root(SOURCE_DATA_ROOT):stage_images(SOURCE_DATA_ROOT,_root)\n"
        "elif not _root.is_dir():raise RuntimeError('Bildroot des Importmanifests fehlt. Import im finalen Notebook wiederholen.')\n")
    add('code',"# Vorher final_workflow_colab.ipynb oder ffhq_incremental_colab.ipynb für den Import ausführen.\n"
        "PREPARED=CACHE/'ffhq'\nassert (PREPARED/'manifest.json').is_file(),f'Importmanifest fehlt: {PREPARED}'\n"
        f"MODELS={['clip','farl','flip','flip_itm'] if legacy else ['hf-clip','siglip2']!r}\n"
        "SCOPES=['accepted','unfiltered']\nSIZES=[20]  # erst 20, später z.B. 100 und None für alle\n"
        "from evaluation.scripts.retrieval_matrix import run\n"
        "from src.data_pipeline.prepare import load_manifest\n"
        "# Gespeicherte Rootpfade prüfen: Windows-Manifest erst in Colab neu importieren.\n"
        "assert Path(load_manifest(PREPARED)['root']).resolve()==DATA_ROOT.resolve(),'Datenroot unterscheidet sich; Import in dieser Laufzeit wiederholen.'\n"
        f"RESULTS=CACHE/'evaluation/retrieval-{'legacy' if legacy else 'modern'}'\n"
        "targets=json.loads((PROJECT/'evaluation/datasets/geometric_targets.json').read_text())\n"
        "print(run(PREPARED,RESULTS,MODELS,scopes=SCOPES,sizes=SIZES,allow_download=ALLOW_MODEL_DOWNLOAD,geometric_targets=targets))\n")
    add('markdown', '## Ergebnisse und menschliche Bewertung\n\n'
        'grids/ enthält Top-5-Raster als PNG/PDF. blind-rating.html lokal öffnen: Modell und Rang '
        'sind verborgen; Ergebnisse mit dem Downloadknopf sichern. blind-key.json separat halten. '
        'Die englischen Übersetzungen sind absichtlich identisch mit der englischen Vergleichsbasis, '
        'keine neue unabhängige Testmenge. Geometrische Ziele sind explizite Beschreibungsattribute, '
        'keine Referenzbildoptimierung. Ohne Ziel ist diese Variante identisch zur Baseline. '
        'Ein Lauf mit 20 Bildern ist eine Funktionsprüfung, keine belastbare Modellrangfolge. '
        'Vergleiche Modelle nur innerhalb identischer collection_fingerprint-Werte.')
    add('code',"import shutil\nfrom google.colab import files\n"
        "archive=shutil.make_archive('/content/retrieval-results','zip',RESULTS)\nfiles.download(archive)\n")
    return dict(nbformat=4,nbformat_minor=5,cells=cells,metadata=dict(accelerator='GPU',kernelspec=dict(name='python3',display_name='Python 3'),language_info=dict(name='python')))


if __name__=='__main__':main()
