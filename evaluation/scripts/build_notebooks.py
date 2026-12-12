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


def snapshot():
    with ZipFile(BytesIO(bundle())) as archive:files={name:archive.read(name) for name in archive.namelist() if name!='manifest.json'}
    for folder in ('scripts','datasets'):
        for path in (ROOT/'evaluation'/folder).glob('*'):
            if path.suffix in ('.py','.json'):files[path.relative_to(ROOT).as_posix()]=path.read_bytes()
    files['evaluation/config.json']=(ROOT/'evaluation/config.json').read_bytes()
    files['manifest.json']=json.dumps({name:hashlib.sha256(data).hexdigest() for name,data in files.items()},sort_keys=True).encode()
    stream=BytesIO()
    with ZipFile(stream,'w',ZIP_DEFLATED) as archive:
        for name,data in sorted(files.items()):
            info=ZipInfo(name,date_time=(1980,1,1,0,0,0));info.compress_type=ZIP_DEFLATED;archive.writestr(info,data)
    return stream.getvalue()


def build(kind):
    cells=[]
    def add(type_,text):
        cell=dict(cell_type=type_,metadata={},source=text.splitlines(keepends=True))
        if type_=='code':cell.update(execution_count=None,outputs=[])
        cells.append(cell)
    add('markdown',('# Qwen: standardisierter deutscher Sprachvergleich' if kind=='qwen' else '# Bildbearbeitungsverfahren auf drei austauschbaren Gesichtern')+
        '\n\nDieses Notebook enthält ausschließlich Quellcode, Konfiguration und textuelle Testfälle. '
        'GPU-Lauf und Paketinstallation sind noch nicht real in Colab geprüft. Vorhandene Gewichte werden aus Caches genutzt. '
        'Große Downloads bleiben standardmäßig ausgeschaltet. Keine Bilder werden veröffentlicht. '
        'Rohantworten, nicht ausgeführte Versuche und Messwerte werden getrennt gespeichert.')
    if kind=='qwen':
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
    add('code',f'import subprocess,sys\nPACKAGES={packages!r}\nsubprocess.run([sys.executable,"-m","pip","install",*PACKAGES],check=True)\n'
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
        'sys.path.insert(0,str(PROJECT));os.chdir(PROJECT)\n')
    if kind=='qwen':
        add('markdown','## Modellinferenz bewusst starten\n\n'
            'Qwen3-14B verwendet die vorhandene NF4-/FP16-Konfiguration und den fixierten Checkpoint. '
            'Der bestehende Lader prüft RAM/VRAM/Cache. Für einen fairen Vergleich dieselben Fälle, dieselbe '
            'Prompt-/Schema-Version und dieselben Decodierparameter verwenden. Entwicklungs- und Testfälle separat berichten. '
            'Der Test bewertet Sprache; erfolgreiche JSON-Ausgabe beweist keine visuelle Änderung.')
        add('code',"RUN_QWEN_14B=False\n"
            "if RUN_QWEN_14B:\n"
            "    from src.face_actions.prepare_colab import build_payload\n"
            "    from src.face_actions.runtime import load_engine\n"
            "    from evaluation.scripts.language_evaluation import run\n"
            "    engine=load_engine(build_payload(),existing=globals().get('engine'))\n"
            "    report=run('qwen3-14b',PROJECT/'evaluation/datasets/language_cases.json',PROJECT/'evaluation/results/language',engine=engine)\n"
            "else: print('Kein großes Modell geladen. RUN_QWEN_14B bei geeigneter GPU bewusst aktivieren.')\n")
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
            "MASKGAN_CHECKPOINT=Path('/content/drive/MyDrive/Composite-Sketching/weights/latest_net_G.pth')\n"
            "ALLOW_MODEL_DOWNLOAD=False\n"
            "command=[sys.executable,'evaluation/scripts/method_comparison.py','--methods',*METHODS,'--maskgan-checkpoint',str(MASKGAN_CHECKPOINT)]\n"
            "if ALLOW_MODEL_DOWNLOAD:command.append('--allow-model-download')\n"
            "subprocess.run(command,check=True)\n")
    add('code',"import shutil\nfrom google.colab import files\n"
        "RESULTS=PROJECT/'evaluation/results'\n"
        "if RESULTS.exists():\n    archive=shutil.make_archive('/content/composite-evaluation-results','zip',RESULTS)\n    files.download(archive)\n"
        "else: print('Noch keine Modellmessungen vorhanden.')\n")
    return dict(nbformat=4,nbformat_minor=5,cells=cells,metadata=dict(accelerator='GPU',kernelspec=dict(name='python3',display_name='Python 3'),language_info=dict(name='python')))


def main():
    output=ROOT/'evaluation/notebooks';output.mkdir(exist_ok=True)
    for kind in ('qwen','methods'):
        path=output/(kind+'_comparison_colab.ipynb');path.write_text(json.dumps(build(kind),ensure_ascii=False,indent=1)+'\n',encoding='utf-8');print(path)


if __name__=='__main__':main()
