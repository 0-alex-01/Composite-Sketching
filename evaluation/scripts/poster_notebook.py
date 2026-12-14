"""Three-stage Colab workflow for the fixed FFHQ embedding poster comparison."""
import base64
import hashlib
import json
import tomllib

from evaluation.scripts.build_notebooks import ROOT,snapshot


def build_notebook(legacy=True):
    from src.integrated_prototype.final_colab import environment_cell,storage_cell
    cells=[]
    def add(kind,text):
        cell=dict(cell_type=kind,metadata={},source=text.splitlines(keepends=True))
        if kind=='code':cell.update(execution_count=None,outputs=[])
        cells.append(cell)
    keys=['clip','farl','flip','flip_itm'] if legacy else ['hf-clip','siglip2']
    specs=json.loads((ROOT/'evaluation/configs/embedding_poster_models.json').read_text(encoding='utf-8'))
    add('markdown','# FFHQ-Startbildsuche: reproduzierbarer Poster-Vergleich\n\n'
        '**Vor der manuellen Bewertung:** Einstellungen, Einrichtung und alle Zellen unter **Treffer erzeugen** ausführen. '
        'Danach **Treffer bewerten** lesen und `blind/annotations.csv` ausfüllen. '
        '**Erst danach:** Zellen unter **Ergebnisse auswerten** ausführen. Bei Wiederverbindung darf Teil 1 erneut laufen: '
        'Galerie, fertige Suchläufe, passende Embeddings und vorhandene Annotationen werden erhalten.\n\n'
        'Hauptvergleich: zehn festgelegte deutsche Prompts P01–P10, Top 5, standardmäßig eine feste Stichprobe '
        'von 2.000 aus den 13.163 akzeptierten FFHQ-Bildern. Alle Modelle verwenden dieselben IDs. '
        'Die Produktionssuche übergibt Deutsch unverändert; hier genauso. `SEARCH_LANGUAGE="en"` ist ein getrenntes '
        'Experiment mit einmal festgelegten Übersetzungen auf derselben Galerie. Explorativ, insbesondere wiederverwendete '
        'Prompt-Ideen P05/P06/P09/P10; keine unabhängige Testmenge.\n\n'
        'Dieses Notebook: **'+('CLIP, FaRL, FLIP, FLIP + ITM' if legacy else 'HF CLIP und SigLIP2 (zusätzliche Varianten)')+'**. '
        'Die ursprünglichen vier Varianten stehen in `retrieval_legacy_comparison_colab.ipynb`; FLIP und FLIP + ITM teilen '
        'denselben Checkpoint. SigLIP2 benötigt eine andere Transformers-Version: dafür das andere Notebook in einer '
        'frischen Laufzeit nutzen, mit denselben Daten-/Ausgabepfaden. Beide können dieselbe Bewertung ergänzen. '
        'Vier tatsächlich ausgeführte historische Modelltests sind im Repo nicht belegt.\n\n'
        'Python 3.12 / GPU wählen. Die Einrichtung prüft Imports in einem frischen Prozess und startet bei Bedarf einmal '
        'neu; danach „Alle ausführen“. Downloads großer Gewichte bleiben aus, bis du sie bewusst aktivierst. '
        'Das Smoke-Test-Ergebnis ist eine technische Vertragsprüfung mit echten Bildern und kontrollierten Testvektoren, '
        'keine Modellgüte oder manuelle Annotation für das Poster.')
    add('code',"# Zentrale Konfiguration – die ersten vier Pfade an deinen Drive anpassen.\n"
        "USE_DRIVE=True\nPROJECT_FOLDER='/content/drive/MyDrive/Composite-Sketching/ffhq-shared'\n"
        "IMAGE_FOLDER='/content/drive/MyDrive/ffhq-dataset/images1024x1024'  # vorhandene Verknüpfung zum freigegebenen FFHQ-Root\n"
        "DATA_SUBFOLDER='daten'\n"
        "MODEL_CACHE_ROOT='/content/drive/MyDrive/Composite-Sketching/model-cache'\n"
        "FILTER_MANIFEST=PROJECT_FOLDER+'/cache/ffhq/manifest.json'  # SQLite-Zwischenstand daneben wird unterstützt\n"
        "GALLERY_SIZE=2000  # alternativ 1000; None für alle 13.163 akzeptierten Bilder\nSEED=42\n"
        "FULL_GALLERY_DIR=PROJECT_FOLDER+'/cache/evaluation/embedding-poster-accepted-13163/gallery'\n"
        "OUTPUT_DIR=PROJECT_FOLDER+'/cache/evaluation/'+(f'embedding-poster-sample-{GALLERY_SIZE}-seed-{SEED}' if GALLERY_SIZE is not None else 'embedding-poster-accepted-13163')\n"
        "BATCH='all'  # ALLE akzeptierten Bilder aus ALLEN vollständig gefilterten Unterordnern\n"
        "EXPECTED_ACCEPTED_COUNT=13163\nEXPECTED_SOURCE_COUNT=70000\n"
        "RATING_GUIDELINES=''  # eigenen Richtlinientext VOR dem ersten Modelllauf hier eintragen; mehrzeilig mit dreifachen Anführungszeichen\n"
        "ALLOW_MODEL_DOWNLOAD=False\nDEVICE='cuda'\nEMBEDDING_BATCH_SIZE=4\n"
        "RUN_MODELS=True\nRUN_SMOKE_TEST=True\nSEARCH_LANGUAGE='de'\nTOP_K=5\n"
        "POSTER_PAIR=('P05','P06')\n"
        f"CHECKPOINTS={[specs[k] for k in keys]!r}\n"
        f"EVALUATION_MODELS={keys!r}  # explizit: ein fehlendes Modell wird nicht stillschweigend entfernt\n"
        "CACHE_ROOTS=[PROJECT_FOLDER+'/cache/ffhq-index',PROJECT_FOLDER+'/cache/evaluation/retrieval-legacy/indexes',PROJECT_FOLDER+'/cache/evaluation/retrieval-modern/indexes',PROJECT_FOLDER+'/cache/face-retrieval',PROJECT_FOLDER+'/cache/evaluation/embedding-poster-accepted-13163/'+SEARCH_LANGUAGE+'/indexes']\n")
    if legacy:
        packages=[line.strip() for line in (ROOT/'experiments/face_retrieval/requirements-colab.txt').read_text().splitlines() if line.strip() and not line.startswith('#')]+['scipy']
    else:
        versions={p['name']:p['version'] for p in tomllib.loads((ROOT/'uv.lock').read_text(encoding='utf-8'))['package']}
        packages=[f'transformers=={versions["transformers"]}','huggingface-hub==0.36.0','pillow','numpy','scipy','matplotlib','sentencepiece']
    imports="import torch,torchvision,numpy,scipy,matplotlib\nfrom PIL import Image,ImageFont,ImageDraw\nfrom transformers import AutoModel,AutoTokenizer\nImageDraw.Draw(Image.new('RGB',(16,16))).text((0,0),'Test')\n"
    add('code',environment_cell(packages,smoke=imports))
    add('code',storage_cell())
    data=snapshot();sha=hashlib.sha256(data).hexdigest()
    add('code',"import base64,hashlib,io,json,zipfile\n"
        f"SOURCE=base64.b64decode({base64.b64encode(data).decode()!r})\nSOURCE_SHA256={sha!r}\n"
        "assert hashlib.sha256(SOURCE).hexdigest()==SOURCE_SHA256\n"
        "PROJECT=Path('/content/composite-poster')/SOURCE_SHA256[:12]\nPROJECT.mkdir(parents=True,exist_ok=True)\n"
        "with zipfile.ZipFile(io.BytesIO(SOURCE)) as archive:archive.extractall(PROJECT)\n"
        "for name,expected in json.loads((PROJECT/'manifest.json').read_text()).items():\n"
        "    assert hashlib.sha256((PROJECT/name).read_bytes()).hexdigest()==expected,name\n"
        "loaded=sys.modules.get('src')\n"
        "if loaded is not None and Path(getattr(loaded,'__file__','')).resolve()!=(PROJECT/'src/__init__.py').resolve():\n"
        "    raise RuntimeError('Andere Quellversion importiert; frische Laufzeit starten.')\n"
        "sys.path.insert(0,str(PROJECT));os.chdir(PROJECT)\n"
        "from src.integrated_prototype.resources import available_ram\n"
        "import torch\nprint('Freier RAM:',available_ram(),'CUDA:',torch.cuda.is_available())\n"
        "if torch.cuda.is_available(): print(torch.cuda.get_device_name(0),'VRAM frei/gesamt:',torch.cuda.mem_get_info())\n")
    add('markdown','## Treffer erzeugen\n\n'
        'Standard: **GALLERY_SIZE=2000**, **SEED=42**, Auswahl aus **13.163 akzeptierten aus 70.000 geprüften Bildern**. '
        'GALLERY_SIZE=1000 verkleinert die Stichprobe; None nutzt den gesamten akzeptierten Bestand. '
        'Die vorhandene Vollgalerie wird wiederverwendet, eine neue Stichprobe separat gespeichert. '
        'Die Auswahl hängt nur vom Seed, Bild-ID und Bildhash ab, nicht von Suchprompts oder Modelltreffern. '
        'Die erwarteten Anzahlen beziehen sich weiterhin auf den Ausgangsbestand, nicht auf die Stichprobe. '
        'Für einen anderen bewusst gewählten Bestand die erwarteten Anzahlen anpassen; nicht einen Zählfehler umgehen. '
        'Für den früheren Teilordner-Versuch BATCH="auto" und beide erwarteten Anzahlen auf None setzen. '
        'Das Filtermanifest wird nur gelesen; es wird nicht erneut gefiltert. Der Root muss dieselben relativen '
        'Pfade wie beim Filtern enthalten; bei `05000/bild.png` also den Ordner **über** `05000` wählen. '
        'Windows- oder temporäre Colab-Pfade werden über IMAGE_FOLDER auf die vorhandenen Originalbilder abgebildet. '
        'Es werden nur akzeptierte Bilder verwendet. Die Stichprobengröße bestimmt den Suchbestand; '
        'EMBEDDING_BATCH_SIZE begrenzt nur den gleichzeitigen Speicherbedarf. Kleinere Galerien sparen Bild-Encoding, '
        'nicht Gewichtsdownloads oder Modellladen. Ergebnisse gelten für die gewählte Galerie; '
        'die zufällige Auswahl ist nicht nach Geschlecht/Haaren/Formen stratifiziert. '
        'Später eintreffende Bilder verändern diesen Versuch nicht. Für einen neuen Vergleich neuen OUTPUT_DIR wählen. '
        '**Eigene Bewertungsrichtlinien vor dem ersten Modelllauf in RATING_GUIDELINES eintragen.** Der Text wird '
        'unverändert im Protokoll und im Blind-Bewertungspaket gespeichert. Die vier Attributurteile und die separate '
        'Ja/Nein-Gesamtbrauchbarkeit bleiben die CSV-Skalen. Bei nachträglicher Änderung neuen Versuch anlegen.')
    add('code',"from evaluation.scripts.poster_gallery import freeze_gallery,freeze_protocol,sample_gallery\n"
        "from evaluation.scripts.poster_retrieval import cache_inventory,catalog,probe_assets,run_models,read_results\n"
        "from src.data_pipeline.prepare import atomic_json\n"
        "DATA_ROOT=Path(IMAGE_FOLDER).expanduser()\n"
        "OUTPUT=Path(OUTPUT_DIR);GALLERY_DIR=OUTPUT/'gallery'\n"
        "print('Vorhandene Galerie prüfen; nur beim erstmaligen Einfrieren wird der Bildbestand aufgelistet …')\n"
        "population=freeze_gallery(FILTER_MANIFEST,Path(FULL_GALLERY_DIR) if GALLERY_SIZE is not None else GALLERY_DIR,\n"
        "    data_root=DATA_ROOT,batch=BATCH,expected_count=EXPECTED_ACCEPTED_COUNT,expected_source_count=EXPECTED_SOURCE_COUNT)\n"
        "gallery=sample_gallery(FULL_GALLERY_DIR,GALLERY_DIR,size=GALLERY_SIZE,seed=SEED,data_root=DATA_ROOT) if GALLERY_SIZE is not None else population\n"
        "EXPERIMENT=OUTPUT/SEARCH_LANGUAGE\n"
        "prompts=json.loads((PROJECT/'evaluation/datasets/embedding_poster_prompts.json').read_text(encoding='utf-8'))\n"
        "protocol=freeze_protocol(EXPERIMENT,prompts,language=SEARCH_LANGUAGE,seed=SEED,top_k=TOP_K,guidelines=RATING_GUIDELINES)\n"
        "inventory=cache_inventory();atomic_json(EXPERIMENT/'cache-inventory.json',inventory)\n"
        "print('Batch:',gallery['batch'],'| Galerie:',gallery['count'],'akzeptierte Bilder | Fingerprint:',gallery['fingerprint'])\n"
        "print('Geprüfter Ausgangsbestand:',gallery['batch_file_count'],'| Status:',gallery['batch_statuses'])\n"
        "if gallery.get('sampling'): print('Stichprobe:',gallery['sampling'])\n"
        "print('HF-Cache:',inventory['hf_hub_cache'],'| PyTorch:',inventory['torch_hub_dir'])\n"
        "for spec in CHECKPOINTS:print(probe_assets(spec,MODEL_CACHE_ROOT,inventory))\n"
        "for query in protocol['queries']:print(query['id'],query['search_text'])\n")
    add('code',"if RUN_SMOKE_TEST:\n"
        "    from evaluation.scripts.poster_smoke import smoke\n"
        "    print(smoke(gallery,EXPERIMENT/'technical-smoke'))\n")
    add('code',"if RUN_MODELS:\n"
        "    print(run_models(GALLERY_DIR,EXPERIMENT,CHECKPOINTS,cache_roots=CACHE_ROOTS,model_cache=MODEL_CACHE_ROOT,\n"
        "        device=DEVICE,allow_download=ALLOW_MODEL_DOWNLOAD,batch_size=EMBEDDING_BATCH_SIZE))\n"
        "results,model_states=read_results(EXPERIMENT,gallery)\n"
        "from evaluation.scripts.poster_review import prepare_review\n"
        "from evaluation.scripts.poster_figures import export_grids,export_blind\n"
        "tasks,key=prepare_review(EXPERIMENT,gallery,protocol,results)\n"
        "export_grids(EXPERIMENT,gallery,protocol,results,EVALUATION_MODELS,pair=POSTER_PAIR)\n"
        "export_blind(EXPERIMENT,gallery,tasks,key)\n"
        "print('Suchläufe:',len(results),'| blinde Bild/Prompt-Aufgaben:',len(tasks),'| Ergebnisse:',EXPERIMENT)\n"
        "print('Fehlende Modelle: last-run-status.json und models/<Modell>/assets.json prüfen. Für erste Downloads ALLOW_MODEL_DOWNLOAD bewusst einschalten und Modellzelle wiederholen.')\n")
    add('markdown','## Treffer bewerten\n\n'
        '**Jetzt pausieren und manuell bewerten.** `blind/` enthält Kontaktbögen, anonymisierte Einzelbilder und '
        '`annotations.csv`. Pro Prompt wird jedes Bild einmal gezeigt; die Reihenfolge ist mit festem Seed gemischt. '
        'Modellnamen und Ränge stehen ausschließlich in `private/blind-key.json` und den separaten unblinden Exporten '
        '(`top5.csv`, `grids/`). Diese während der Bewertung nicht öffnen.\n\n'
        'CSV: jede Attributzeile in `rating` mit **erfüllt**, **teilweise erfüllt**, **nicht erfüllt** oder '
        '**nicht beurteilbar** ausfüllen. '
        'Alternativ in `rating`: **2** = erfüllt, **1** = teilweise erfüllt, **0** = nicht erfüllt, **NB** = nicht beurteilbar. '
        'Intern werden 2/1/0 als 1/0.5/0 ausgewertet; NB bleibt unbekannt. '
        '`usable` mindestens einmal pro Bild mit **ja** oder **nein**; wiederholte Angaben müssen übereinstimmen. '
        '`reason` ist optional. IDs und andere Spalten unverändert lassen. '
        'Deine vorab eingetragenen Richtlinien stehen in `blind/ANLEITUNG.txt` und `protocol.json`; bei allen Modellen '
        'dieselben Anker verwenden. Bei vier Varianten und zehn Prompts sind höchstens 200 Bild/Prompt-Paare zu '
        'bewerten, durch gemeinsame Treffer meist weniger – nicht der gesamte Bestand von 13.163 Bildern. '
        'Gesamtbrauchbarkeit: wesentliche Merkmale passen und übrige Abweichungen sind mit Dialogoperationen plausibel '
        'bearbeitbar. „Mann/Frau“ separat nach visueller Passung zur Angabe beurteilen, keine Geschlechtsidentität ableiten. '
        'Leere Felder bleiben fehlend. Auch „nicht beurteilbar“ wird nicht als null gewertet.\n\n'
        'Bewertungen in derselben CSV auf Drive speichern, alternativ ZIP herunterladen, CSV bearbeiten und unter '
        'demselben Drive-Pfad wieder ablegen. Ein erneuter Lauf bewahrt vorhandene Eingaben. Wenn du zusätzliche Modelle '
        'ergänzt, werden nur neue Aufgaben angehängt. Im technischen Smoke-Test liegen ausdrücklich künstliche '
        'Kontrollbewertungen; diese niemals in die echte CSV übernehmen.')
    add('code',"print('Bewertungsdatei:',EXPERIMENT/'blind/annotations.csv')\n"
        "from evaluation.scripts.poster_archive import make_review_archive\nfrom google.colab import files\n"
        "review_zip=make_review_archive(EXPERIMENT/'blind','/content/blind-review.zip')\n"
        "files.download(review_zip)  # enthält keine Modell-/Rangzuordnung\n")
    add('markdown','## Ergebnisse auswerten\n\n'
        '**Nach dem Speichern der echten manuellen Bewertungen** nur die folgenden Zellen erneut ausführen. '
        'EVALUATION_MODELS legt den Vergleich ausdrücklich fest; ein nicht gelaufenes Modell verkleinert die '
        'Bewertungsgrundlage nicht stillschweigend. Es zählen nur Prompts, deren Top 5 bei allen ausgewählten Modellen '
        'vollständig hinsichtlich aller Attribute und Gesamtbrauchbarkeit bewertet sind. '
        'Hit@5 und Precision@5 verwenden exakt diesen gemeinsamen Prompt-Satz. '
        'Für einen bewusst kleineren Modellvergleich EVALUATION_MODELS oben ändern und diese Auswertungszellen ausführen; '
        'Rohdaten bleiben erhalten. Rohscores sind keine modellübergreifenden Qualitätswerte.')
    add('code',"from evaluation.scripts.poster_review import evaluate\n"
        "from evaluation.scripts.poster_figures import hit_chart\n"
        "results,model_states=read_results(EXPERIMENT,gallery)\n"
        "metrics=evaluate(EXPERIMENT,gallery,protocol,results,EVALUATION_MODELS)\n"
        "chart=hit_chart(EXPERIMENT,metrics)\n"
        "print((EXPERIMENT/'auswertung.txt').read_text(encoding='utf-8'))\n"
        "print('Gemeinsame Prompts:',metrics['common_prompts'],'| Noch offen:',metrics['pending'])\n"
        "from IPython.display import display\nimport pandas as pd\n"
        "display(pd.read_csv(EXPERIMENT/'poster-table.csv'))\n"
        "display(pd.DataFrame([row for row in metrics['attributes'] if row['prompt_id'] in ('P03','P04')]))\n"
        "if chart: print('Hit@5 PDF/PNG:',chart)\n"
        "else: print('Noch keine echte gemeinsame Bewertung – keine Hit@5-Grafik.')\n"
        "print('Poster-Raster:',EXPERIMENT/'grids','| Tabelle: poster-table.csv | Rohwerte: model-summary.csv | Attribute: attribute-summary.csv')\n")
    add('code',"from evaluation.scripts.poster_archive import make_archive\nfrom google.colab import files\n"
        "archive=make_archive(EXPERIMENT,'/content/embedding-poster-results.zip',\n"
        "    extra_files=[(path,'gallery/'+path.name) for path in (GALLERY_DIR/'manifest.json',GALLERY_DIR/'gallery.csv')])\n"
        "files.download(archive)\n")
    return dict(nbformat=4,nbformat_minor=5,cells=cells,metadata=dict(accelerator='GPU',kernelspec=dict(name='python3',display_name='Python 3'),language_info=dict(name='python')))
