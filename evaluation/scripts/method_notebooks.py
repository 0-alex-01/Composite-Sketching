"""Standalone notebook per image model plus a CPU-only comparison notebook."""
import base64
import hashlib
import inspect
import json
import tomllib

from src.integrated_prototype.colab_setup import install_environment,installed_versions

NOTEBOOKS={
    'warp':'methods_warp_colab.ipynb',
    'maskgan':'methods_maskgan_colab.ipynb',
    'sdxl':'methods_sdxl_colab.ipynb',
    'flux-fill':'methods_flux_fill_colab.ipynb',
    'flux-kontext':'methods_flux_kontext_colab.ipynb',
}
TITLES={'warp':'Lokales Warping','maskgan':'MaskGAN global und lokal','sdxl':'SDXL Inpainting',
    'flux-fill':'FLUX Fill','flux-kontext':'FLUX Kontext'}


def build(profile=None):
    from evaluation.scripts.build_notebooks import snapshot,ROOT
    if profile is not None and profile not in NOTEBOOKS:raise ValueError('Unbekanntes Bildmodellprofil.')
    collector=profile is None;cells=[]
    def add(kind,text):
        cell=dict(cell_type=kind,metadata={},source=text.splitlines(keepends=True))
        if kind=='code':cell.update(execution_count=None,outputs=[])
        cells.append(cell)
    add('markdown',('# Methodenvergleich: gemeinsame Bildtabelle' if collector else '# Bildauswertung: '+TITLES[profile])+ '\n\n'
        'Drei feste Wünsche auf denselben drei Bildern: Nase breiter, Lippen voller, natürlicher Vollbart. '
        'Jeder Wunsch beginnt beim unveränderten Original. Masken und Landmarken werden einmal auf Drive eingefroren. '
        +('Dieses Notebook sammelt gespeicherte Ergebnisse ohne ein Bildmodell zu laden; CPU genügt. '
          if collector else 'Dieses Notebook lädt ausschließlich das gewählte Bildmodell. Eine eigene Python-3.12-Laufzeit verwenden; bei Wiederverwendung vorher die Python-Sitzung neu starten. ')+
        'Die echte neue GPU-Ausführung dieser Fassung ist noch nicht geprüft. Dateien enthalten nur Quellcode, keine privaten Bilder oder Gewichte.')
    config="USE_DRIVE=True\nPROJECT_FOLDER='/content/drive/MyDrive/Composite-Sketching/ffhq-shared'\nEXPERIMENT_NAME='methods-three-prompts-v2'\nMODEL_CACHE_ROOT='/content/model-cache'\n"
    if not collector:
        config+=f"METHOD_PROFILE={profile!r}\nRUN_MODELS=True\nALLOW_MODEL_DOWNLOAD=True\n"
        config+="IMAGE_ROOT='/content/drive/MyDrive/Composite-Sketching/daten/05000'\nIMAGE_NAMES=['05026.png','05563.png','05960.png']\n"
        config+="MASKGAN_CHECKPOINT=''  # leer: übliche Projekt-/Cachepfade prüfen; auch originales Checkpoint-ZIP erlaubt\nMASKGAN_UPLOAD_IF_MISSING=True  # sonst lokale .pth oder ZIP in Colab auswählen\n"
        config+="FLUX_QUANTIZATION='nf4'  # explizites Profil: nf4 oder full; keine automatische Umschaltung\nMODEL_REVISION=None  # tatsächlicher HF-Commit wird vor dem Laden aufgelöst und protokolliert\n"
        config+="SDXL_CPU_OFFLOAD=False  # SDXL bleibt allein auf der GPU; True bewusst als kleineres Speicherprofil wählen\n"
    add('code',config)
    data=snapshot();sha=hashlib.sha256(data).hexdigest()
    add('code',"import base64,hashlib,io,json,sys,zipfile,os\nfrom pathlib import Path\n"
        f"SHA256={sha!r}\nSOURCE=base64.b64decode({base64.b64encode(data).decode()!r})\n"
        "assert hashlib.sha256(SOURCE).hexdigest()==SHA256\nPROJECT=Path('/content/composite-methods')/SHA256[:12]\nPROJECT.mkdir(parents=True,exist_ok=True)\n"
        "with zipfile.ZipFile(io.BytesIO(SOURCE)) as archive: archive.extractall(PROJECT)\n"
        "for name,expected in json.loads((PROJECT/'manifest.json').read_text()).items():\n    assert hashlib.sha256((PROJECT/name).read_bytes()).hexdigest()==expected,name\n"
        "loaded=sys.modules.get('src')\nif loaded is not None and Path(getattr(loaded,'__file__','')).resolve()!=(PROJECT/'src/__init__.py').resolve():\n    raise RuntimeError('Andere Projektversion importiert. Python-Sitzung neu starten; alle Zellen erneut ausführen.')\n"
        "sys.path.insert(0,str(PROJECT));os.chdir(PROJECT)\n")
    add('code',"if USE_DRIVE:\n    from google.colab import drive\n    drive.mount('/content/drive')\n"
        "elif str(PROJECT_FOLDER).startswith('/content/drive/'):\n    raise ValueError('Ohne Drive PROJECT_FOLDER bewusst auf /content/... setzen.')\n"
        "from src.integrated_prototype.colab_setup import configure_caches\nconfigure_caches(MODEL_CACHE_ROOT)\n"
        "EXPERIMENT=Path(PROJECT_FOLDER)/'cache/evaluation/methods'/EXPERIMENT_NAME\n"
        "if not EXPERIMENT_NAME or Path(EXPERIMENT_NAME).name!=EXPERIMENT_NAME: raise ValueError('EXPERIMENT_NAME muss ein einzelner Ordnername sein.')\n"
        "import shutil\nprint('Versuch:',EXPERIMENT)\nprint('Cache frei (GiB):',round(shutil.disk_usage(MODEL_CACHE_ROOT).free/2**30,1))\n")
    if profile=='maskgan':
        add('markdown','## MaskGAN-Gewichte finden\n\n'
            'Es wird zuerst in üblichen Projektordnern und im lokalen Cache gesucht, ohne den gesamten FFHQ-Bestand zu durchlaufen. '
            'Falls die Datei fehlt, öffnet sich eine Dateiauswahl. Auf dem Laptop '
            '`data/maskgan/checkpoints/label2face_512p/latest_net_G.pth` oder `maskgan_checkpoints.zip` wählen. '
            'Das originale ZIP wird lokal entpackt; es wird kein Code daraus ausgeführt. '
            'Ein fehlender Checkpoint ist kein Qualitätsfehler von MaskGAN. Die lokale Kopie bleibt bis zum Löschen der Colab-VM erhalten.')
        add('code',"from evaluation.scripts.method_checkpoints import resolve_maskgan_checkpoint\n"
            "checkpoint_cache=Path(MODEL_CACHE_ROOT)/'maskgan'\n"
            "try:\n    MASKGAN_CHECKPOINT=resolve_maskgan_checkpoint(MASKGAN_CHECKPOINT,\n        roots=(Path(PROJECT_FOLDER),Path(PROJECT_FOLDER).parent),cache_dir=checkpoint_cache)\n"
            "except FileNotFoundError as error:\n    if not MASKGAN_UPLOAD_IF_MISSING: raise\n    print(error)\n"
            "    from google.colab import files\n    upload_dir=checkpoint_cache/'upload'\n    upload_dir.mkdir(parents=True,exist_ok=True)\n"
            "    uploaded=files.upload(target_dir=str(upload_dir))\n    if len(uploaded)!=1: raise ValueError('Genau eine MaskGAN-.pth oder das Checkpoint-ZIP auswählen.')\n"
            "    uploaded_path=upload_dir/Path(next(iter(uploaded))).name\n    del uploaded\n"
            "    MASKGAN_CHECKPOINT=resolve_maskgan_checkpoint(uploaded_path,cache_dir=checkpoint_cache)\n"
            "print('Verwendeter MaskGAN-Checkpoint:',MASKGAN_CHECKPOINT)\n")
    lock=tomllib.loads((ROOT/'uv.lock').read_text(encoding='utf-8'));versions={p['name']:p.get('version') for p in lock['package']}
    packages=['numpy','scipy','pillow','matplotlib']
    smoke="import numpy,scipy,matplotlib\nfrom PIL import Image\n"
    if not collector:
        packages+=['mediapipe==1.2.3']
        smoke+='import mediapipe\n'
    if profile=='maskgan':
        source=next(p['source']['git'] for p in lock['package'] if p['name']=='pyfacer');url,commit=source.split('#')
        packages.append('pyfacer @ git+'+url.split('?')[0]+'@'+commit);smoke+='import facer,torch\n'
    if profile in ('sdxl','flux-fill','flux-kontext'):
        packages += [f'diffusers=={versions["diffusers"]}',f'transformers=={versions["transformers"]}',
            f'accelerate=={versions["accelerate"]}','bitsandbytes==0.48.2','sentencepiece','protobuf']
        smoke+='import torch,diffusers,transformers,bitsandbytes\nassert torch.cuda.is_available(), "CUDA-GPU erforderlich"\n'
    bootstrap='import hashlib,importlib.metadata,json,os,subprocess,sys\nfrom pathlib import Path\n'
    bootstrap+=f'SMOKE={smoke!r}\n'
    bootstrap+='\n'.join(inspect.getsource(f) for f in (installed_versions,install_environment))
    bootstrap+="\nif sys.version_info[:2]!=(3,12): raise RuntimeError('Python 3.12 wählen: Laufzeitversion 2026.07.')\n"
    bootstrap+=f"state=install_environment({packages!r},'/content/composite-methods-environment',smoke={smoke!r})\n"
    bootstrap+="if state['restart']:\n    print('Einmaliger Python-Neustart nach Installation. Danach alle Zellen erneut ausführen.',flush=True)\n    os.kill(os.getpid(),9)\n"
    add('code',bootstrap)
    if not collector:
        if profile.startswith('flux'):
            add('markdown','## Speicherprofil und Modellzugriff\n\n'
                '`nf4` quantisiert T5 und Transformer in getrennten Ladephasen. Der Textencoder wird vor dem Bildmodell freigegeben; '
                'der Transformer nutzt die GPU exklusiv. `full` ist eine ausdrückliche Alternative mit höherem RAM-Bedarf. '
                'Quantisierung und tatsächlicher Checkpoint-Commit werden im Ergebnis gespeichert. '
                'Zugriff auf das FLUX-Modell im eigenen Hugging-Face-Konto freigeben und einen Colab-Secret `HF_TOKEN` hinterlegen. '
                '[NF4-Dokumentation](https://huggingface.co/docs/diffusers/v0.36.0/en/quantization/bitsandbytes). '
                'Die Ausführung auf der konkreten GPU muss noch bestätigt werden.')
            add('code',"try:\n    from google.colab import userdata\n    token=userdata.get('HF_TOKEN')\n    if token: os.environ['HF_TOKEN']=token\nexcept Exception:\n    pass  # vorhandene HF-Anmeldung oder Cache werden weiterhin verwendet\n")
        add('markdown','## Gemeinsame Eingaben und Modelllauf\n\n'
            'Beim ersten Modelllauf werden die drei Originale auf 512×512 gebracht und die Masken gespeichert. '
            'Version 2 verwendet wie der Prototyp innen weichgezeichnete Maskenränder (2 Pixel). '
            'SDXL rechnet intern mit 1024 Pixeln; Bart nutzt den echten Prototyp-Gesichtsausschnitt. Die Ausgabe bleibt 512×512. '
            'Weitere Modelle verwenden exakt diese Dateien und prüfen ihre Hashes. Andere Bilder oder Prompts benötigen einen neuen EXPERIMENT_NAME. '
            'Warping und MaskGAN erhalten feste geometrische Aufträge; die Diffusionsmodelle erhalten dieselben gespeicherten englischen Prompts. '
            'Warping/MaskGAN unterstützen keinen neuen Vollbart: Diese Zellen werden als N/A markiert. '
            'MaskGAN global/lokal sind zwei Ausgabevarianten desselben geladenen Generators. '
            'Modellfehler bleiben sichtbar und bereits gespeicherte Bilder erhalten. Ein CUDA-Speicherabbruch stoppt den Modelllauf.')
        add('code',"from evaluation.scripts.method_workflow import prepare_experiment\n"
            "if not (EXPERIMENT/'shared/manifest.json').is_file():\n    from src.landmarks.model import download_model,model_info\n    download_model() if ALLOW_MODEL_DOWNLOAD else model_info()\n"
            "manifest=prepare_experiment(EXPERIMENT,[Path(IMAGE_ROOT)/name for name in IMAGE_NAMES],allow_download=ALLOW_MODEL_DOWNLOAD)\n"
            "from evaluation.scripts.method_table import preview_inputs\nfrom IPython.display import display,Image\n"
            "display(Image(filename=str(preview_inputs(EXPERIMENT,manifest))))\n")
        add('code',"if RUN_MODELS:\n    from evaluation.scripts.method_workflow import run_model\n"
            "    outcome=run_model(EXPERIMENT,METHOD_PROFILE,allow_download=ALLOW_MODEL_DOWNLOAD,\n"
            "        maskgan_checkpoint=MASKGAN_CHECKPOINT,flux_quantization=FLUX_QUANTIZATION,revision=MODEL_REVISION,\n"
            "        sdxl_cpu_offload=SDXL_CPU_OFFLOAD,source_sha256=SHA256)\n"
            "    print('Status:',outcome['status'])\n    print('Gesichert:',outcome['run'])\n"
            "    from google.colab import files\n    files.download(str(outcome['archive']))\nelse: print('Nur Eingaben vorbereitet; kein Bildmodell geladen.')\n")
    else:
        add('markdown','## Gespeicherte Ergebnisse zusammenführen\n\n'
            'Nach den einzelnen Modellläufen dieses Notebook mit demselben PROJECT_FOLDER und EXPERIMENT_NAME ausführen. '
            'Je Modell wird der neueste Lauf verwendet; fehlende oder fehlgeschlagene Läufe werden sichtbar gekennzeichnet. '
            'Es entstehen pro Eingangsbild drei Prompt-Zeilen und Spalten für Original, Warping, MaskGAN global/lokal, SDXL, FLUX Fill und FLUX Kontext. '
            'Ausgabe: PNG/PDF-Matrizen, eine eigenständig öffnende HTML-Bildtabelle, Original-/Ergebnis-PNGs und CSV. '
            'Keine automatische Qualitätsrangfolge: Pixelunterschiede messen Veränderung, keine Zielerfüllung. '
            'Das Bildmodell wird hier nicht geladen; nur zuvor gespeicherte Bilder werden verglichen.')
        add('code',"from evaluation.scripts.method_workflow import collect\nfrom IPython.display import display,Image\n"
            "comparison=collect(EXPERIMENT)\nfor path in comparison['pages']:display(Image(filename=str(path)))\n"
            "print('Bildtabelle:',comparison['folder']/'index.html')\nfrom google.colab import files\nfiles.download(str(comparison['archive']))\n")
    name='methods_comparison_colab.ipynb' if collector else NOTEBOOKS[profile]
    metadata=dict(kernelspec=dict(name='python3',display_name='Python 3'),language_info=dict(name='python'),colab=dict(name=name))
    if not collector and profile!='warp':metadata['accelerator']='GPU'
    return dict(nbformat=4,nbformat_minor=5,cells=cells,metadata=metadata)
