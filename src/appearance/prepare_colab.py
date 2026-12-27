"""Self-contained manual SDXL notebook. No LLM, API key or tunnel."""
import base64
import hashlib
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

ROOT=Path(__file__).resolve().parents[2]


def build_notebook():
    stream=BytesIO()
    names=['src/appearance/'+name+'.py' for name in ('__init__','colors','masks','beard','service','packages','inpainting',
        'gpu_service','gpu_tunnel','remote_inpainting','variants','diagnostics')]
    names+=['src/landmarks/__init__.py','src/landmarks/mapping.py']
    with ZipFile(stream,'w',ZIP_DEFLATED) as archive:
        archive.writestr(ZipInfo('src/__init__.py',date_time=(1980,1,1,0,0,0)),b'')
        for name in sorted(names):
            item=ZipInfo(name,date_time=(1980,1,1,0,0,0));item.compress_type=ZIP_DEFLATED
            archive.writestr(item,(ROOT/name).read_bytes())
    bundle=stream.getvalue();digest=hashlib.sha256(bundle).hexdigest()
    cells=[]
    def add(kind,source):
        cell=dict(cell_type=kind,metadata={},id=f'appearance-{len(cells):02}',source=source.splitlines(keepends=True))
        if kind=='code':cell.update(execution_count=None,outputs=[])
        cells.append(cell)
    add('markdown','# Bart und Frisur: manueller SDXL-Test\n\n'
        '1. Eine **GPU-Laufzeit** wählen, getrennt vom Qwen-Notebook.\n'
        '2. Lokal Bild und Maske vorbereiten und **Testpaket für Colab erstellen**.\n'
        '3. Hier die Zellen ausführen und `request.zip` oder das Dreierpaket `seed-requests.zip` hochladen.\n'
        '4. Die heruntergeladene Ergebnis-ZIP lokal importieren.\n\n'
        'Kein Sprachmodell, Dialog, API-Key oder Tunnel. Bild und Maske werden durch den Upload '
        'in Colab verarbeitet. SDXL wird beim ersten Lauf heruntergeladen und einmal geladen. '
        'Colab-Nutzungsgrenzen gelten. Bartentfernung erzeugt plausible Haut; Kiefer, Lippen '
        'und Ähnlichkeit visuell prüfen. Außerhalb der Maske werden Originalpixel übernommen.\n\n'
        '[Modell](https://huggingface.co/diffusers/stable-diffusion-xl-1.0-inpainting-0.1) · '
        '[Speicheroptimierung](https://huggingface.co/docs/diffusers/optimization/memory)')
    add('code',"import subprocess, sys\n"
        "subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet',\n"
        "    'diffusers>=0.35,<0.37', 'transformers>=4.44,<5', 'accelerate>=1,<2', 'safetensors>=0.4', 'pillow', 'numpy'], check=True)\n"
        "import torch\n"
        "if not torch.cuda.is_available():\n    raise RuntimeError('Unter Laufzeit einen GPU-Laufzeittyp auswählen.')\n"
        "print('GPU:', torch.cuda.get_device_name(0))\n")
    add('code',"import base64, hashlib, io, sys, zipfile\nfrom pathlib import Path\n"
        f"BUNDLE_SHA256 = {digest!r}\n"
        f"bundle = base64.b64decode({base64.b64encode(bundle).decode()!r})\n"
        "assert hashlib.sha256(bundle).hexdigest() == BUNDLE_SHA256\n"
        "bundle_root = Path('/content/appearance_manual') / BUNDLE_SHA256[:12]\n"
        "bundle_root.mkdir(parents=True, exist_ok=True)\n"
        "with zipfile.ZipFile(io.BytesIO(bundle)) as archive:\n    archive.extractall(bundle_root)\n"
        "foreign = [name for name, module in list(sys.modules.items()) if name.startswith('src.') and\n"
        "    getattr(module, '__file__', None) and 'appearance_manual' not in str(module.__file__)]\n"
        "if foreign:\n    raise RuntimeError('Andere Projektmodule geladen. Eine separate Laufzeit verwenden.')\n"
        "for name in list(sys.modules):\n    if name == 'src' or name.startswith('src.'):\n        del sys.modules[name]\n"
        "sys.path.insert(0, str(bundle_root))\n"
        "from src.appearance.packages import load_request\n"
        "from src.appearance.inpainting import SdxlInpainter\n"
        "from src.appearance.variants import read_batch,run_batch\n"
        "print('Manueller Code bereit:', BUNDLE_SHA256[:12])\n")
    add('markdown','## Testpaket auswählen\n\nDiese Zelle für jedes weitere Paket erneut ausführen. '
        'Bildgröße, Maske, Parameter und Bildbindung werden vor dem Modellladen geprüft.')
    add('code',"from google.colab import files\n"
        "uploaded = files.upload()\n"
        "if len(uploaded) != 1:\n    raise ValueError('Genau ein Einzel- oder Dreierpaket auswählen.')\n"
        "request_path = bundle_root / 'request.zip'\n"
        "request_path.write_bytes(next(iter(uploaded.values())))\n"
        "with zipfile.ZipFile(request_path) as archive:\n    is_batch='batch.json' in archive.namelist()\n"
        "if is_batch:\n    prepared=read_batch(request_path)\n    source,mask,request=load_request(io.BytesIO(prepared[0][1]))\n    print('Drei validierte Varianten, gleiches Bild und gleiche Maske. Seeds:',[load_request(io.BytesIO(data))[2]['parameters']['seed'] for _,data in prepared])\n"
        "else:\n    source, mask, request = load_request(request_path)\n"
        "print('Aufgabe:', request['operation'], '| Größe:', source.size)\n"
        "print('Bildbeschreibung:', request['prompt'])\n"
        "display(source.resize((min(512, source.width), max(1, round(source.height*min(512, source.width)/source.width)))))\n")
    add('markdown','## Modell einmal laden und bearbeiten\n\nDer erste Lauf benötigt Download- und Ladezeit. '
        'Weitere Pakete verwenden dieselbe Pipeline. CPU-Offloading spart GPU-Speicher. '
        'Keine Echtzeit zugesichert. Bei Speichermangel mit 512 oder 768 Pixeln testen.')
    add('code',"previous = globals().get('inpainter')\n"
        "inpainter = SdxlInpainter(pipeline=getattr(previous, 'pipeline', None))\n"
        "from datetime import datetime,timezone\n"
        "output_root=Path('/content/appearance_results')/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')\n"
        "outcome = run_batch(inpainter,request_path,output_root,progress=print) if is_batch else inpainter.run(request_path,output_root,progress=print)\n"
        "print(outcome.get('metrics',outcome.get('results')))\n"
        "from PIL import Image\n"
        "if not is_batch:\n    display(Image.open(Path(outcome['folder']) / 'comparison.png'))\n"
        "else:\n    print('seed-results.zip im Labor bei derselben Gruppe importieren. Noch keine Variante automatisch übernommen.')\n"
        "files.download(outcome['archive'])\n")
    return dict(nbformat=4,nbformat_minor=5,metadata=dict(accelerator='GPU',
        kernelspec=dict(name='python3',display_name='Python 3'),language_info=dict(name='python'),
        colab=dict(name='appearance_inpainting.ipynb')),cells=cells)


def main():
    target=ROOT/'notebooks'/'appearance'/'appearance_inpainting.ipynb'
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(build_notebook(),ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
    print(target)


if __name__=='__main__':main()
