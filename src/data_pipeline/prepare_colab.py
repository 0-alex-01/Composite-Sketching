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
        'Dieses Notebook liest die Originale direkt aus deinem vorhandenen, auch freigegebenen Drive-Bildordner. '
        'Es kopiert keine Bilder auf deinen Laptop, in deinen eigenen Drive oder in eine vollständige Colab-Arbeitskopie. '
        'Standardmäßig werden nur Filterlisten und Prüfberichte gespeichert. Embeddings sind optional. '
        'Der Quellcode-Snapshot enthält keine Bilder und keine Modellgewichte. '
        'SigLIP2 ist ein mehrsprachiger Vergleichskandidat, CLIP die Baseline; eine Überlegenheit ist nicht gemessen. '
        '**Python 3.12** wählen (Laufzeitversion 2026.07). Für den Filter genügt CPU, für Embeddings ist GPU sinnvoll. '
        'Nach erfolgreicher Ersteinrichtung startet die Python-Sitzung einmal automatisch neu; danach erneut Alle ausführen. '
        'Qwen und SDXL werden hier nicht geladen. Der Google-Drive-Lauf muss vom Nutzer bestätigt werden.')
    add('code',"# Hier die vorhandenen Pfade einstellen. IMAGE_FOLDER ist unabhängig vom Ausgabeordner.\n"
        "USE_DRIVE=True\n"
        "PROJECT_FOLDER='/content/drive/MyDrive/Composite-Sketching/ffhq-shared'\n"
        "IMAGE_FOLDER='/content/drive/MyDrive/ffhq-dataset/images1024x1024'\n"
        "DATA_SUBFOLDER='daten'  # nur Rückfallwert für alternative Speicherorte\n"
        "MODEL_CACHE_ROOT='/content/model-cache'\n"
        "IMPORT_LIMIT=None  # ALLE Bilder, keine Begrenzung auf acht\n"
        "FILTER_WORKERS='auto'  # CPU/RAM prüfen; automatisch bis zu 4 Prozesse\n"
        "FILTER_BATCH_SIZE=32  # maximal wartende Aufträge, KEINE Bilder/s-Angabe\n"
        "FILTER_CHECKPOINT_EVERY=100  # gebündelte SQLite-Speicherung, besonders für Drive\n"
        "BUILD_EMBEDDINGS=False  # zunächst nur filtern; später ausdrücklich True setzen\n"
        "MODEL='siglip2'\n"
        "ALLOW_MODEL_DOWNLOAD=False\n"
        "START_SEARCH_SERVICE=False\n")
    versions={p['name']:p['version'] for p in tomllib.loads((ROOT/'uv.lock').read_text(encoding='utf-8'))['package']}
    packages=[f'transformers=={versions["transformers"]}',f'pillow=={versions["pillow"]}',
              'huggingface_hub>=0.30,<1','numpy','scipy','sentencepiece','protobuf','mediapipe==1.2.3','matplotlib']
    from src.integrated_prototype.final_colab import environment_cell,storage_cell
    smoke="import numpy,scipy,mediapipe\nfrom PIL import Image,ImageFont,ImageDraw\nfrom transformers import AutoModel,AutoProcessor\nImageDraw.Draw(Image.new('RGB',(16,16))).text((0,0),'Test')\n"
    add('code',environment_cell(packages,smoke=smoke))
    add('markdown','## Freigegebenen Bestand einbinden\n\n'
        'In Drive für **ffhq-dataset** eine Verknüpfung in **Meine Ablage** anlegen. '
        'Damit ist keine Kopie des Bestands erforderlich. IMAGE_FOLDER muss auf den Ordner mit '
        '00000/, 01000/, ... zeigen, nicht auf den eigenen Ausgabeordner. Den tatsächlichen Pfad '
        'nach dem Mount im Colab-Dateibrowser prüfen. PROJECT_FOLDER ist ein eigener, beschreibbarer Ordner. '
        'Der getrennte Standard ffhq-shared vermeidet eine Vermischung mit alten Importen aus anderen Datenroots.')
    add('code',storage_cell())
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
        "sys.path.insert(0,str(PROJECT));os.chdir(PROJECT)\n")
    add('markdown','## Private Bilder einbinden\n\n'
        'Mount optional Google Drive; ändere DATA_ROOT auf den Ordner mit deinen FFHQ-Teilordnern. '
        'Keine Bilder werden durch diesen Code veröffentlicht. Der Import verändert keine Originaldateien. '
        'Das kleine MediaPipe-Modell wird in der folgenden Zelle bei Bedarf explizit eingerichtet. '
        'FILTER_WORKERS steuert dauerhaft geladene CPU-Prozesse; auto berücksichtigt verfügbare CPUs und RAM. '
        'FILTER_BATCH_SIZE=32 hält höchstens 32 Aufträge bereit; es ist keine Durchsatzgarantie. '
        'Viele kleine Dateien auf Drive und die CPU-Zahl können den Durchsatz begrenzen; dieser Filter nutzt keine GPU. '
        'Der Fortschritt zeigt echte Bilder/s, Cachetreffer und eine grobe Restzeit. '
        'Starte keine zweite Notebookkopie auf demselben Cache. Bei einer Aktualisierung zuerst den alten Lauf stoppen, '
        'dann die aktuelle Notebookdatei in einer frischen Sitzung mit denselben Pfaden ausführen. '
        'Bereits gespeicherte Filterentscheidungen bleiben gültig; REBUILD ist nicht nötig. '
        'Bei normalem Abbruch werden bereits übernommene Ergebnisse gespeichert. Nach hartem Kernelabbruch '
        'können die letzte noch ungespeicherte Transaktion und wartende Aufträge erneut geprüft werden. '
        '**Filterversion resilient-workers-v1:** Nach 180 Sekunden ohne Antwort oder Prozessabbruch wird der '
        'betroffene Prozess beendet und dasselbe Bild genau einmal in einem frischen Prozess wiederholt. '
        'Bei erneutem Fehler stoppt der Lauf ohne falsche Bildentscheidung. Der Fehler mit Logauszug wird '
        'nach Möglichkeit dauerhaft unter CACHE/ffhq/runs/failure-*.json gesichert. '
        'Bei wiederholten Hängern FILTER_WORKERS=1 und FILTER_BATCH_SIZE=8 einstellen und mit denselben Pfaden fortsetzen. '
        'Ein Laufzeitfehler ist kein Grund, den Filtercache zu löschen oder REBUILD einzuschalten.')
    add('code',"DATA_ROOT=SOURCE_DATA_ROOT\n"
        "assert DATA_ROOT.is_dir(),f'FFHQ-Ordner fehlt: {DATA_ROOT}'\n"
        "from src.landmarks.model import download_model\ndownload_model()\n"
        "from src.data_pipeline.prepare import prepare\n"
        "manifest=prepare(DATA_ROOT,CACHE/'ffhq',limit=IMPORT_LIMIT,workers=FILTER_WORKERS,\n"
        "    batch_size=FILTER_BATCH_SIZE,checkpoint_every=FILTER_CHECKPOINT_EVERY)\n"
        "print(manifest['statistics'])\n"
        "print('Filterlisten und Berichte:',CACHE/'ffhq')\n"
        "print('Originalbilder bleiben unverändert unter:',DATA_ROOT)\n")
    add('markdown','## Filterergebnisse prüfen\n\n'
        'Unter CACHE/ffhq liegen **accepted.csv**, **review.csv**, **rejected.csv**, '
        '**manifest.json** und Kontaktbögen. Jeder Kontaktbogen zeigt nur die ersten maximal 20 Bilder '
        'seines Status, keine vollständige Sichtprüfung des ganzen Bestands. '
        'review bedeutet manuell prüfen, nicht automatisch freigeben. Die Standardprüfung erkennt '
        'keine Hände/Masken/sonstigen Verdeckungen zuverlässig vollständig. '
        'Manuelle Entscheidungen können in overrides.csv mit den Spalten id,status,reason gespeichert werden; '
        'die id aus review.csv übernehmen, danach die Filterzelle erneut ausführen. '
        'Unveränderte automatische Prüfungen werden wiederverwendet. Ergebnisse werden gebündelt '
        'in manifest.sqlite gesichert; nach Unterbrechung dieselben Pfade verwenden und fortsetzen. '
        'Keine Cachedateien löschen oder den Datenroot während eines Imports wechseln.')
    add('code',"from collections import Counter\n"
        "stats=manifest['statistics']\n"
        "print('Status:',stats['statuses'])\n"
        "print('Neu geprüft:',stats['filtered'],'| Cache:',stats['cache_hits'],\n"
        "      '| gemessen:',round(stats['filtered_per_second'],2),'neue Bilder/s')\n"
        "review_reasons=stats['review_reasons']\n"
        "print('Häufigste Review-Gründe (ein Bild kann mehrere haben):')\n"
        "for reason,count in Counter(review_reasons).most_common(15):print(f'  {reason}: {count}')\n"
        "print('Die Qualitätsgrenzen wurden für mehr Tempo nicht gelockert.')\n")
    add('markdown','## Modell und Index\n\n'
        'Erst ALLOW_MODEL_DOWNLOAD bewusst auf True setzen, falls Gewichte fehlen und Ressourcen passen. '
        'Vorhandene HF-Gewichte werden direkt aus dem Standardcache genutzt. '
        'Wiederhole nach neuen Teilordnern nur die Import- und Indexzellen: unveränderte Vektoren bleiben im Cache. '
        'Der Index enthält standardmäßig nur accepted-Bilder; unsichere Fälle zuerst über overrides.csv prüfen.')
    add('code',"encoder=None\n"
        "if BUILD_EMBEDDINGS:\n"
        "    from src.data_pipeline.embeddings import HFEncoder,build_index,SearchIndex\n"
        "    encoder=HFEncoder(MODEL,allow_download=ALLOW_MODEL_DOWNLOAD)\n"
        "    index=build_index(CACHE/'ffhq',CACHE/'ffhq-index',encoder,batch_size=4)\n"
        "    search=SearchIndex(CACHE/'ffhq-index',encoder=encoder)\n"
        "    result=search.search('Ein Mann mit dunkelbraunen Haaren, länglichem Gesicht und einer breiten Nase')\n    print(result)\n"
        "else: print('Nur Filterlisten erstellt. Kein Text-Bild-Modell geladen; Embeddings sind ausgeschaltet.')\n")
    add('markdown','## Optional: Suche mit dem lokalen Studio verbinden\n\n'
        'Für wenig lokalen RAM kann das Text-Bild-Modell in dieser GPU-Laufzeit bleiben. '
        'Setze START_SEARCH_SERVICE nur bewusst auf True. Der authentifizierte Dienst überträgt ausschließlich '
        'Beschreibungen, Treffer-IDs und Prüfsummen; die Originalbilder lädt das Studio aus deinem lokalen Bestand. '
        'Nutze eine Laufzeit, deren Nutzungsbedingungen externe Webdienste erlauben. Codes privat halten und Dienst am Ende stoppen.')
    add('code',"if START_SEARCH_SERVICE:\n"
        "    if encoder is None:raise RuntimeError('Zuerst BUILD_EMBEDDINGS=True setzen und die Indexzelle ausführen.')\n"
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
