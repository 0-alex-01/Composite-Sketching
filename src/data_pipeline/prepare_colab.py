"""Build a self-contained, checksum-verified Colab index/evaluation notebook."""
import base64
import hashlib
import json
from pathlib import Path
import tomllib
from src.integrated_prototype.prepare_colab import bundle

ROOT=Path(__file__).resolve().parents[2]


def build_notebook():
    cells=[]
    def add(kind,source):
        cell=dict(cell_type=kind,metadata={},source=source.splitlines(keepends=True))
        if kind=='code':cell.update(execution_count=None,outputs=[])
        cells.append(cell)
    add('markdown','# FFHQ: inkrementeller Import und deutsche Startbildsuche\n\n'
        'Dieses Notebook lädt keine FFHQ-Bilder aus dem Internet. Binde deinen privaten Bildbestand ein. '
        'Der Quellcode-Snapshot enthält keine Bilder und keine Modellgewichte. '
        'SigLIP2 ist ein mehrsprachiger Vergleichskandidat, CLIP die Baseline; eine Überlegenheit ist nicht gemessen. '
        'GPU-Laufzeit empfohlen. Installation und Inferenz wurden lokal auf Syntax geprüft, nicht in Colab ausgeführt. '
        'Nutze für Qwen/SDXL die separaten Dienstnotebooks, damit die Modelle nicht gleichzeitig RAM/VRAM belegen.')
    versions={p['name']:p['version'] for p in tomllib.loads((ROOT/'uv.lock').read_text(encoding='utf-8'))['package']}
    packages=[f'transformers=={versions["transformers"]}',f'pillow=={versions["pillow"]}',
              'huggingface_hub>=0.30,<1','numpy','scipy','sentencepiece','protobuf','mediapipe==1.2.3','matplotlib']
    add('code',"import subprocess,sys\n"
        f"PACKAGES={packages!r}\n"
        "subprocess.run([sys.executable,'-m','pip','install',*PACKAGES],check=True)\n"
        "import torch\nprint('Python',sys.version,'Torch',torch.__version__,'CUDA',torch.cuda.is_available())\n"
        "if torch.cuda.is_available(): print(torch.cuda.get_device_name(0),torch.cuda.mem_get_info())\n")
    data=bundle();sha=hashlib.sha256(data).hexdigest()
    add('code',"import base64,hashlib,io,json,sys,zipfile\nfrom pathlib import Path\n"
        f"SNAPSHOT_SHA256={sha!r}\nSOURCE=base64.b64decode({base64.b64encode(data).decode()!r})\n"
        "assert hashlib.sha256(SOURCE).hexdigest()==SNAPSHOT_SHA256\n"
        "PROJECT=Path('/content/composite-sketching')/SNAPSHOT_SHA256[:12]\nPROJECT.mkdir(parents=True,exist_ok=True)\n"
        "with zipfile.ZipFile(io.BytesIO(SOURCE)) as archive: archive.extractall(PROJECT)\n"
        "for name,expected in json.loads((PROJECT/'manifest.json').read_text()).items():\n"
        "    assert hashlib.sha256((PROJECT/name).read_bytes()).hexdigest()==expected,name\n"
        "loaded=sys.modules.get('src')\n"
        "if loaded is not None and Path(getattr(loaded,'__file__','')).resolve()!=(PROJECT/'src/__init__.py').resolve():\n"
        "    raise RuntimeError('Andere Projektversion importiert; frische Colab-Laufzeit verwenden.')\n"
        "sys.path.insert(0,str(PROJECT))\n")
    add('markdown','## Private Bilder einbinden\n\n'
        'Mount optional Google Drive; ändere DATA_ROOT auf den Ordner mit deinen FFHQ-Teilordnern. '
        'Keine Bilder werden durch diesen Code veröffentlicht. Der Import verändert keine Originaldateien. '
        'Das kleine MediaPipe-Modell wird in der folgenden Zelle bei Bedarf explizit eingerichtet.')
    add('code',"from google.colab import drive\ndrive.mount('/content/drive')\n"
        "DATA_ROOT=Path('/content/drive/MyDrive/Composite-Sketching/daten')\n"
        "CACHE=Path('/content/drive/MyDrive/Composite-Sketching/cache')\nCACHE.mkdir(parents=True,exist_ok=True)\n"
        "assert DATA_ROOT.is_dir(),f'FFHQ-Ordner fehlt: {DATA_ROOT}'\n"
        "from src.landmarks.model import download_model\ndownload_model()\n"
        "from src.data_pipeline.prepare import prepare\nmanifest=prepare(DATA_ROOT,CACHE/'ffhq')\n"
        "print(manifest['statistics'])\n")
    add('markdown','## Modell und Index\n\n'
        'Erst ALLOW_MODEL_DOWNLOAD bewusst auf True setzen, falls Gewichte fehlen und Ressourcen passen. '
        'Vorhandene HF-Gewichte werden direkt aus dem Standardcache genutzt. '
        'Wiederhole nach neuen Teilordnern nur die Import- und Indexzellen: unveränderte Vektoren bleiben im Cache. '
        'Der Index enthält standardmäßig nur accepted-Bilder; unsichere Fälle zuerst über overrides.csv prüfen.')
    add('code',"from src.data_pipeline.embeddings import HFEncoder,build_index,SearchIndex\n"
        "MODEL='siglip2'  # alternativ 'hf-clip'; beide verwenden einen getrennten Index\n"
        "ALLOW_MODEL_DOWNLOAD=False\n"
        "encoder=HFEncoder(MODEL,allow_download=ALLOW_MODEL_DOWNLOAD)\n"
        "index=build_index(CACHE/'ffhq',CACHE/'ffhq-index',encoder,batch_size=4)\n"
        "search=SearchIndex(CACHE/'ffhq-index',encoder=encoder)\n"
        "result=search.search('Ein Mann mit dunkelbraunen Haaren, länglichem Gesicht und einer breiten Nase')\nprint(result)\n")
    add('markdown','## Optional: Suche mit dem lokalen Studio verbinden\n\n'
        'Für wenig lokalen RAM kann das Text-Bild-Modell in dieser GPU-Laufzeit bleiben. '
        'Setze START_SEARCH_SERVICE nur bewusst auf True. Der authentifizierte Dienst überträgt ausschließlich '
        'Beschreibungen, Treffer-IDs und Prüfsummen; die Originalbilder lädt das Studio aus deinem lokalen Bestand. '
        'Nutze eine Laufzeit, deren Nutzungsbedingungen externe Webdienste erlauben. Codes privat halten und Dienst am Ende stoppen.')
    add('code',"START_SEARCH_SERVICE=False\n"
        "if START_SEARCH_SERVICE:\n"
        "    from src.data_pipeline.search_service import start_service\n"
        "    from src.appearance.gpu_tunnel import start_tunnel\n"
        "    server,token=start_service(CACHE/'ffhq-index',encoder=encoder)\n"
        "    tunnel=start_tunnel(server.server_port,CACHE/'search-tunnel')\n"
        "    print('Studio → Colab verbinden → Startbilder suchen')\n"
        "    print('Dienst-Adresse:',tunnel.url)\n    print('Verbindungscode:',token)\n"
        "else: print('Externer Suchdienst bleibt ausgeschaltet.')\n")
    add('markdown','## Index lokal übernehmen\n\n'
        'Kopiere nur ffhq-index in den lokalen Cache. Die Bilder und Gewichte bleiben an ihrem bisherigen Ort. '
        'Danach lokal: `.venv/Scripts/python.exe -m src.data_pipeline rebind --index .cache/ffhq-index --root ../data`. '
        'Dieser Schritt prüft alle Bild-Fingerprints. Für neue Textanfragen muss derselbe Encoder lokal verfügbar sein; '
        'ein Bildindex allein ersetzt das Textmodell nicht. Bei zu wenig lokalem RAM den optionalen Suchdienst '
        'oben mit dem Studio verbinden. Der echte Colab-/Tunnel-Durchlauf bleibt noch zu prüfen.')
    return dict(nbformat=4,nbformat_minor=5,cells=cells,metadata=dict(kernelspec=dict(name='python3',display_name='Python 3'),language_info=dict(name='python'),colab=dict(name='ffhq_incremental_colab.ipynb')))


def main():
    path=ROOT/'notebooks/ffhq_incremental_colab.ipynb'
    path.write_text(json.dumps(build_notebook(),ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
    print(path)


if __name__=='__main__':main()
