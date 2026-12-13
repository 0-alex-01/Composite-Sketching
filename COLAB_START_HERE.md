# Colab: hier anfangen

## 1. Den vollständigen Prototyp ausprobieren

Öffne **[notebooks/final_workflow_colab.ipynb](notebooks/final_workflow_colab.ipynb)** in Google Colab. Ein Repository-Clone und ein lokaler Modellserver sind dafür nicht erforderlich. Quellcode, HTML, CSS und JavaScript sind als prüfsummengeprüfter Snapshot enthalten; private Bilder und Gewichte sind nicht eingebettet.

1. GPU und **Python 3.12** wählen. Colab bietet laut [offizieller Laufzeitübersicht](https://research.google.com/colaboratory/runtime-version-faq.html) dafür unter anderem Laufzeitversion **2026.07**. Die neuere Python-3.13-Laufzeit ist für diese Paketkombination nicht freigegeben.
2. `IMAGE_FOLDER` auf den vollständigen vorhandenen Drive-Bildpfad setzen, z.B. `/content/drive/MyDrive/daten` oder `/content/drive/MyDrive/data`. Die Bilder dürfen außerhalb von `Composite-Sketching` liegen und müssen nicht verschoben werden. `PROJECT_FOLDER` bestimmt unabhängig davon den Speicherort für Ergebnisse und Filter-/Indexcache. `DATA_SUBFOLDER` wird nur als Rückfallwert bzw. ohne Drive verwendet.
3. Für die erste bewusste Bereitstellung fehlender Modellgewichte `ALLOW_MODEL_DOWNLOAD=True` setzen. Sonst bleibt jeder große Download ausgeschaltet. Vorhandene Gewichte werden im konfigurierten Cache direkt verwendet.
4. Zellen von oben nach unten ausführen. Die Installation wird mit einem Import-/GPU-Test in einem frischen Python-Prozess geprüft. Nach der ersten erfolgreichen Installation startet die Python-Sitzung **einmal automatisch neu**. Wiederverbindung abwarten und **Alle ausführen** wählen. Die geprüfte Installation wird wiederverwendet; kein wiederholtes Pillow-Update bei jedem Lauf.
5. **`IMPORT_LIMIT=None` beibehalten: Der gesamte vorhandene Bildbestand wird verarbeitet.** `EMBEDDING_BATCH_SIZE=4` bedeutet vier Bilder pro GPU-Schritt, keine Begrenzung auf vier oder acht Bilder. Der Qualitätsimport meldet gefundene, akzeptierte, zur Prüfung vorgemerkte und abgelehnte Bilder. Die Indexzelle verarbeitet alle akzeptierten Bilder; `review` lässt sich über `cache/ffhq/overrides.csv` nach Sichtprüfung freigeben. Anschließend die Import- und Indexzellen erneut ausführen. Unveränderte Vektoren bleiben erhalten.
6. Das **Gesichter Studio erscheint direkt unter der Startzelle** in einem großen Iframe. Das ist die echte Browseroberfläche über den privaten Kernelproxy deiner Colab-Sitzung, kein öffentlich eingerichteter Tunnel. Suche, Startbildwahl, Bearbeitung, 3/5 Varianten und Export finden dort statt. Der [offizielle Colab-Code](https://github.com/googlecolab/colabtools/blob/main/google/colab/output/_util.py) empfiehlt Iframes, weil separate Proxyfenster durch Browser-Speicherpartitionierung gestört werden können.
7. Vor dem Beenden **Sitzung als ZIP speichern**. Zusätzlich kann die letzte Notebookzelle Sitzung und Diagnose sichern.

### Festgelegter Bildablauf: Drive dauerhaft, Colab-Platte für Berechnung

| Inhalt | Speicherort | Verhalten |
|---|---|---|
| FFHQ-Originale | Beliebiger vorhandener Drive-Ordner, über `IMAGE_FOLDER` angegeben | Unverändert und dauerhaft; unabhängig vom Projektordner |
| Arbeitskopie aller Bilder | `/content/composite-images/<Bestands-ID>/` | Vollständige lokale Kopie, nur neue/geänderte Dateien werden nachgeführt; nach einer neuen VM wiederhergestellt |
| Filterentscheidungen, Sichtungslisten, Embeddings und Ergebnisse | `MyDrive/Composite-Sketching/cache/` | Dauerhaft, inkrementell wiederverwendet |
| Große Modellgewichte | `/content/model-cache/` | Temporär, ohne doppelte Gewichtskopien; Downloads nur mit ausdrücklichem Flag |

Das ist die Voreinstellung `USE_DRIVE=True`, `STAGE_IMAGES=True`. Wenn die Bilder bereits in Drive liegen, genügt ihr vorhandener Rootpfad in `IMAGE_FOLDER`. Sonst alle vorhandenen Teilordner einmal an einen frei gewählten Ort in Drive hochladen. Morgen neue Teilordner danebenlegen und im Notebook die Quellcode-/Datenzelle, Qualitätsimport und Indexzelle erneut ausführen. Es gibt keine Auswahl der ersten acht Bilder. Die Indexausgabe nennt Gesamtzahl, neu berechnete Vektoren und Cachetreffer.

Colab kann nicht direkt auf Bilder auf deinem Laptop zugreifen. Ein rein lokaler Lauf benötigt lokal verfügbare Modelle und genügend RAM/GPU; das ist auf dem bisher geprüften Laptop für den vollständigen Modellablauf ungeeignet. Die temporäre lokale Kopie oben liegt auf **Colabs Platte**, nicht im RAM und nicht auf dem Laptop. Google empfiehlt, viele kleine Drive-Lesezugriffe zu reduzieren; bei sehr großen Beständen sind Archive zum lokalen Entpacken eine weitere Möglichkeit ([Colab-FAQ](https://research.google.com/colaboratory/faq.html)). Das Notebook verwendet deine vorhandene Ordnerstruktur und prüft vor dem Kopieren den freien Plattenplatz. Bei Platzmangel kann `STAGE_IMAGES=False` schon vor dem ersten Import gesetzt werden, um direkt aus Drive zu lesen. Danach denselben Datenroot beibehalten, damit der Filtercache zugeordnet bleibt.

Ohne Drive ist `USE_DRIVE=False` weiterhin möglich: vollständigen Bestand über den Colab-Dateibrowser nach `/content/composite-private/daten/` hochladen. Es gibt auch dort kein Bildlimit, aber nach dem Löschen der VM gehen Bilder, Index und Ergebnisse ohne manuellen Export verloren. Der Dateidialog hält hochgeladene Bytes während des Uploads zusätzlich im RAM; für große Mengen den Dateibrowser bzw. den empfohlenen Drive-Ablauf verwenden.

Die Paketinstallation erhält Colabs vorhandene Torch-/Torchvision-/Torchaudio-/NumPy-Versionen über Constraints. Sie prüft unter anderem Pillow-Textzeichnung, MediaPipe, FACER, Transformer-/Diffusionsklassen und CUDA, bevor das Projekt geladen wird. Installation und Diagnose stehen unter `/content/composite-setup/install.log`; eine fehlgeschlagene Installation erhält keinen Erfolgsmarker. Ein leerer HF-Cache ist ein normaler Erststart.

`MODEL_CACHE_ROOT` zeigt standardmäßig auf `/content/model-cache`: Modellgewichte verbrauchen damit nicht versehentlich das oft kleine Drive-Kontingent. Dieser Cache verschwindet beim Zurücksetzen der Laufzeit. Wenn bereits ein ausreichend großer privater Modellcache in Drive existiert, diesen Pfad eintragen. Darunter werden `huggingface/` und `torch/` verwendet. Es werden keine vorhandenen großen Gewichte umkopiert. Daten-/Index-/Ergebnisdateien liegen separat im privaten Projektcache auf Drive.

Für dauerhaft gespeicherte Gewichte `USE_DRIVE=True` und `MODEL_CACHE_ROOT='/content/drive/MyDrive/Composite-Sketching/model-cache'` setzen. Das Notebook mountet Drive vor dem Anlegen der Cacheverzeichnisse. Vollständige Gewichte werden dort direkt wiederverwendet; ein bestehender temporärer Cache wird nicht automatisch übertragen. Das Laden aus Drive kann länger dauern. Erst nach ausreichender Platzprüfung fehlende Gewichte mit `ALLOW_MODEL_DOWNLOAD=True` bereitstellen.

Ein einzelner Logeintrag `AsyncIOLoopKernelRestarter: restarting kernel (1/5)` direkt nach der Erfolgsmeldung der Installationszelle gehört zum vorgesehenen einmaligen Neustart. Danach Wiederverbindung abwarten und **Alle ausführen** wählen. Die zusätzlichen Hinweise zu Debugger/frozen modules oder Websocket-Pingwerten beweisen keinen Projektfehler. Wiederholte Neustarts ohne Erfolgsmeldung sind dagegen gesondert zu untersuchen.

`PRELOAD_MODELS=True` ist im finalen Notebook Standard: Qwen und SDXL werden vor dem Öffnen des Studios geladen und bleiben im GPU-Speicher. SDXL verwendet in diesem Modus kein CPU-Offloading. Auch eine Startbildsuche verdrängt die beiden Modelle nicht; nur das zusätzlich geladene Suchmodell wird nach der Bildwahl freigegeben. Bei zu wenig Speicher wird vor dem Laden abgebrochen, ohne automatisch auf ein anderes Modell zu wechseln. Die konservative Startprüfung verlangt mit Qwen3-14B **21,5 GiB freien VRAM**, mit Qwen3-4B **13,5 GiB** sowie 8 GiB freien RAM. Das sind Planungsgrenzen, keine gemessenen Garantien für jede Auflösung oder GPU. Ein kleineres Qwen-Profil muss bewusst gewählt und separat auf Sprachqualität geprüft werden.

`PRELOAD_MODELS=False` verwendet weiterhin den speichersparenden exklusiven Modellwechsel, mit erneutem Laden beim Wechsel. FACER und MediaPipe bleiben auf der CPU. Vorladen verschiebt das Laden in die Startzelle; Textinferenz und Diffusion benötigen weiterhin Rechenzeit. Ein vollständiger echter GPU-Test der gleichzeitigen Residency steht aus.

`QWEN_PROFILE` unterstützt:

| Profil | Verwendung | Vorprüfung für GPU (gesamt / frei) | eingeplanter freier Downloadcache |
|---|---|---|---|
| `qwen3-14b` | bisheriger stärkerer Kandidat, Standard | 14 / 12 GiB | 35 GiB |
| `qwen3-4b` | kleinerer funktionaler Vergleich | 6 / 4 GiB | 12 GiB |
| `qwen2.5-1.5b` | kleiner Vergleichskandidat | 3 / 2 GiB | 6 GiB |

Diese Grenzen sind konservative Vorprüfungen, keine neu gemessenen Qualitäts- oder Speicherergebnisse. `USE_QWEN=False` verwendet die klar begrenzte deutsche Regelsteuerung. Kleinere Modelle sind nicht automatisch gleichwertig in der Interpretation. Jeder Modellvergleich verwendet dieselbe aktuelle Grammatik und NF4/FP16-Konfiguration.

## 2. Die einzelnen Evaluationen durchführen

### Nur den freigegebenen FFHQ-Bestand filtern, ohne Bildkopien

`notebooks/ffhq_incremental_colab.ipynb` ist dafür der Einstieg. Im Drive-Webinterface für `ffhq-dataset` eine Verknüpfung in „Meine Ablage“ anlegen. Im Notebook `IMAGE_FOLDER='/content/drive/MyDrive/ffhq-dataset/images1024x1024'` auf den tatsächlich sichtbaren Pfad setzen. `PROJECT_FOLDER='/content/drive/MyDrive/Composite-Sketching/ffhq-shared'` ist dein eigener Ausgabeordner. Dieser neue, getrennte Cache vermeidet einen Datenroot-Konflikt mit früheren Prototyp-Importen.

**Großer Bestand / paralleler Filter:** Die aktuelle Notebookfassung verwendet `FILTER_WORKERS='auto'`, `FILTER_BATCH_SIZE=32` und `FILTER_CHECKPOINT_EVERY=100`. Auto nutzt bis zu vier CPU-Prozesse, begrenzt durch sichtbare CPUs und freien RAM. Jeder Prozess lädt sein MediaPipe-Modell einmal und liest neue Bilder für den Standardfilter einmal ein. Die Warteschlange kann mit `FILTER_BATCH_SIZE=50` vergrößert werden; das sind höchstens 50 ausstehende Aufträge, keine Zusage von 50 Bildern/s. Es werden nur die Bildpfade vorgehalten, nicht 50 vollständige Bildstapel im RAM. Einzelne CPU-Prozesse prüfen jeweils ein Bild; dieser Filter verwendet keine GPU.

Für eine Aktualisierung während eines 70.000-Bilder-Laufs zuerst den alten Lauf unterbrechen, dann die aktuelle Notebookdatei in einer frischen Python-Sitzung öffnen. `IMAGE_FOLDER` und `PROJECT_FOLDER` exakt beibehalten, `IMPORT_LIMIT=None` und `BUILD_EMBEDDINGS=False` verwenden. Keine parallelen Notebookkopien mit demselben Cache starten. Prozesszahl, Warteschlangengröße und Speicherintervall ändern keine Qualitätsgrenzen und keine Filteridentität; bereits gespeicherte Entscheidungen werden wiederverwendet. Normaler Abbruch sichert die vom Hauptprozess übernommenen Ergebnisse. Bei einem harten Kernel-/VM-Abbruch können die letzte ungespeicherte Transaktion und noch wartende Ergebnisse erneut geprüft werden. `FILTER_CHECKPOINT_EVERY=1` erhält die frühere Speicherung je Bild, verursacht aber mehr Drive-Schreibzugriffe.

Die Fortschrittsanzeige nennt gemessene neue Bilder/s, Cachetreffer, vorläufige Review-Zahl und grobe Restzeit. Nach dem Lauf zeigt eine eigene Zelle die häufigsten Review-Gründe aus `statistics.json`; ein Bild kann mehrere haben. Im früheren lokalen 1.000-Bilder-Bericht waren etwa `mouth_open` (559) und `pose_yaw` (255) häufig. Das ist keine Messung deines aktuellen 70.000er-Bestands. Die Qualitätsregeln werden für Tempo oder eine höhere Annahmequote nicht automatisch gelockert. Direkte Drive-Lesezugriffe und CPU-Zahl können den Durchsatz weiterhin begrenzen; 20–50 Bilder/s sind nicht nachgewiesen.

Gleichwertiger CLI-Aufruf für einen bereits eingebundenen Bestand:

```bash
python -m src.data_pipeline prepare --root /content/drive/MyDrive/ffhq-dataset/images1024x1024 --output /content/drive/MyDrive/Composite-Sketching/ffhq-shared/cache/ffhq --workers auto --batch-size 50 --checkpoint-every 100
```

Python 3.12 verwenden; CPU genügt für den Standardfilter. `IMPORT_LIMIT=None`, `BUILD_EMBEDDINGS=False`, `START_SEARCH_SERVICE=False` beibehalten und alle Zellen ausführen. Nach der einmaligen automatischen Installations-Neustartphase erneut alle Zellen ausführen. Es gibt keine vollständige Arbeitskopie und keinen Qwen-/SDXL-Lader. Der Filter liest alle Originale direkt; CSVs, SQLite-Fortschritt, Manifest und Kontaktbögen landen unter `PROJECT_FOLDER/cache/ffhq/` im eigenen Drive. Kontaktbögen sind Vorschauen von maximal 20 Bildern je Status. review-Fälle anhand der CSV/Bilder prüfen, gegebenenfalls `overrides.csv` mit `id,status,reason` anlegen und die Filterzelle erneut ausführen. Standardfilterung allein garantiert keine vollständige Hand-/Verdeckungsfreiheit.

Bei einer unterbrochenen Colab-Sitzung dieselben Pfade verwenden und erneut starten: abgeschlossene Einzelprüfungen liegen bereits in SQLite und werden wiederverwendet. Später neue Teilordner in derselben Quelle hinzufügen und die Filterzelle erneut ausführen. Embeddings bei Bedarf getrennt mit `BUILD_EMBEDDINGS=True` und bewusstem Downloadflag erstellen. Für den späteren vollständigen Prototyp denselben `PROJECT_FOLDER` und `IMAGE_FOLDER` sowie `STAGE_IMAGES=False` wählen; damit verwendet er denselben Filtercache.

**Filterlauf `resilient-workers-v1`:** Bei 180 Sekunden ohne Antwort, Prozessabbruch oder ungültiger Prozessantwort wird nur der betroffene Prozess beendet und dasselbe Bild einmal in einem neuen Prozess wiederholt. Ein zweiter Fehler stoppt den Lauf; er wird nicht als Qualitätsurteil über das Bild gespeichert. Die Fehlermeldung enthält Bildpfad, Prozesscode und Logauszug; nach Möglichkeit liegt zusätzlich `cache/ffhq/runs/failure-*.json` auf Drive. Die konkrete Ursache eines Hängers lässt sich erst aus diesem Log eingrenzen. Bei wiederholten Problemen aktuelle Notebookdatei in frischer Sitzung mit denselben Pfaden öffnen und `FILTER_WORKERS=1`, `FILTER_BATCH_SIZE=8`, `FILTER_CHECKPOINT_EVERY=100` verwenden. Cache nicht löschen und kein REBUILD einschalten. Das Laufzeit-Update verändert keine Qualitätsregeln und invalidiert bestehende Filterentscheidungen nicht. Die aktive Fassung erscheint vor der Auflistung als `Filterversion: resilient-workers-v1`.

**Dialogfassung `face-actions-v1.4`:** Kiefer und Kinn werden als ganze Kontur behandelt; eine ausdrücklich einseitige Anfrage wird nicht stillschweigend beidseitig ausgeführt. „Kinn spitzer“ verwendet `chin_roundness`, nicht `jaw_width`. Lippen-/Augenbrauen-Dicke und horizontale Breite/Länge werden getrennt geklärt. Neue explizite Merkmale ersetzen offene alte Rückfragen; eine Antwort wie „beide Lippen“ ersetzt keine noch fehlende Dimensionsangabe. Informationsfragen erhalten konkrete, aus dem tatsächlichen Katalog abgeleitete Optionen ohne Modellaufruf. Widerspricht eine Modellantwort diesen Umfangsregeln, wird einmal neu interpretiert; eine erneut widersprüchliche Antwort führt nur zu einer Rückfrage. Beide Modellantworten bleiben zur Diagnose erhalten. Dies ist eine Anwendungsprüfung, kein nachträglich als korrekt gezähltes Qwen-Ergebnis.

**Aktuelle Dialogfassung `face-actions-v1.5` (13.12.2026):** Neue vollständige Wünsche ersetzen auch innerhalb derselben Nase offene Rückfragen. Kurze Antworten wie „der Oberlippe“ behalten die ursprüngliche Änderung und Intensität. Farberhalt und koordinierte Substantive werden nicht als unabhängige Änderungen auseinandergerissen. Qwen erhält ausdrückliche Zuordnungen für Amorbogen, Lidöffnung, deklarative Frisurwünsche und Haarhelligkeit. `face.chin_angularity` formt die Kinnunterkante getrennt von den Kieferecken. Für isolierte Nasenspitzenlänge/3D-Abflachung existiert weiterhin kein Regler; die Antwort muss die Grenze und verfügbare Alternativen erklären. Wiederholte falsche Fragen/Zuordnungen werden einmal zur Neuinterpretation zurückgegeben, niemals regelbasiert in einen angeblichen Qwen-Erfolg umgeschrieben.

Für diese Fassung die aktuelle Datei `notebooks/final_workflow_colab.ipynb` in einer frischen Sitzung öffnen. Eine bereits geöffnete Notebookkopie aktualisiert sich nicht automatisch. Die Studiozelle zeigt Modellkennung, Revision und Prompt-Version. Für Qualitätsvergleiche `QWEN_PROFILE` und Decodierparameter gleich halten; ein Profilwechsel ist ein eigener Vergleich. Die Sitzungs-ZIP enthält in `history.json` zusätzlich `interpretations`: Nutzertext, tatsächlichen Modellrequest, Rohantwort, Modellmetadaten und gegebenenfalls beide Korrekturversuche, auch für abgelehnte Wünsche. Bei unerwarteten Rückfragen diese ZIP sichern.

Im Qwen-Vergleichsnotebook wird zusätzlich `language_cases_v15_dialogue.json` unter `evaluation/results/dialogue-v15/` ausgewertet. Das sind 22 bekannte Nutzerregressionen, keine unbekannten Testfälle. Die Auswertung ruft das Rohmodell ohne Dialogabsicherung auf; ein erfolgreicher lokaler Anwendungstest belegt keine gemessene Qwen-Trefferrate.

Das Qwen-Vergleichsnotebook prüft zusätzlich `evaluation/datasets/language_cases_v14_dialogue.json`: 20 bekannte Regressionen aus dem gemeldeten Dialog einschließlich Folgeantworten. Diese werden unter `evaluation/results/dialogue-v14/` getrennt von den bisherigen Fällen gespeichert. Es sind Entwicklungs-/Regressionsfälle, keine neue unabhängige Testmenge. Echte neue Qwen-Ergebnisse liegen erst nach deinem GPU-Lauf vor.

Die folgenden Notebooks sind eigenständig. Jeweils eine frische Python-3.12-GPU-Laufzeit verwenden. Kein Notebook setzt ein anderes importiertes Quellpaket voraus; Daten und Cachepfade werden ausdrücklich angegeben.

| Aufgabe | Notebook | Einstellungen |
|---|---|---|
| Import, echte inkrementelle Embeddings, optional Suchdienst für Laptop | [ffhq_incremental_colab.ipynb](notebooks/ffhq_incremental_colab.ipynb) | `DATA_ROOT`, `CACHE`, Modell, Downloadflag |
| Qwen 1.5B / 4B / 14B | [qwen_comparison_colab.ipynb](evaluation/notebooks/qwen_comparison_colab.ipynb) | `RUN_MODELS=True`, Modelle, Downloadflag |
| Zusätzlicher Poster-Vergleich HF-CLIP / SigLIP2 | [retrieval_comparison_colab.ipynb](evaluation/notebooks/retrieval_comparison_colab.ipynb) | Daten-/Filterpfad, `CHECKPOINTS`, `OUTPUT_DIR`, `EVALUATION_MODELS` |
| Poster-Hauptvergleich CLIP / FaRL / FLIP / FLIP-ITM | [retrieval_legacy_comparison_colab.ipynb](evaluation/notebooks/retrieval_legacy_comparison_colab.ipynb) | dieselbe eingefrorene Galerie, eigene ältere Paketumgebung |
| Warping / MaskGAN global/lokal / SDXL / FLUX | [methods_comparison_colab.ipynb](evaluation/notebooks/methods_comparison_colab.ipynb) | drei Bildpfade, `METHODS`, `TASKS`, MaskGAN-Pfad |
| Neue Konturen | dasselbe Methoden-Notebook | `RUN_CONTOUR_CASES=True` |
| Vier Dialogfolgen mit menschlicher Masken-/Seedwahl | dasselbe Methoden-Notebook | `RUN_SEQUENCE_CASES=True`; Anzeigen und Fragen beantworten |
| Referenzfallstudie | dasselbe Methoden-Notebook | `RUN_REFERENCE_CASE=True`, Referenz, eigene Beschreibung, später Sitzungs-ZIP |

**Warum zwei Retrieval-Notebooks?** FLIP nutzt seine ursprüngliche Transformers-4.40.2-Umgebung; SigLIP2 benötigt eine neuere Version. Ein gemeinsames Paketupdate würde einen der beiden Wege beschädigen. Für den Poster-Vergleich beide Notebooks mit denselben Daten-/Ausgabepfaden verwenden: dieselbe Galerie wird einmal eingefroren und alle Modellläufe ergänzen dasselbe Experiment. `hf-clip` und das originale OpenAI-CLIP sind ausdrücklich verschiedene Adapterbedingungen; FLIP und FLIP-ITM teilen denselben Checkpoint.

**Aktueller Poster-Ablauf:** [Anleitung und geprüfter Stand](evaluation/EMBEDDING_POSTER_GUIDE.md). Zuerst **Treffer erzeugen** (zehn feste deutsche Prompts P01–P10, Top 5, standardmäßig **2.000 feste Bilder mit Seed 42 aus den 13.163 akzeptierten**; `GALLERY_SIZE=1000` für einen kleineren Lauf oder `None` für alle), dann **Treffer bewerten** (`blind/annotations.csv`), danach **Ergebnisse auswerten**. Beide Notebooks müssen dieselbe Größe und denselben Seed verwenden. Die 13.163/70.000-Anzahlprüfung gilt weiterhin für den Ausgangsbestand; Stichproben haben eigene Ausgabeordner. Eigene Richtlinien vor dem ersten Modelllauf in `RATING_GUIDELINES` eintragen; sie werden unverändert im Protokoll und Blindpaket gesichert. Die manuelle Bewertung bleibt bei Wiederholungen erhalten. Hit@5/P@5 zählen nur die gemeinsame vollständig bewertete Prompt-Schnittmenge ausdrücklich ausgewählter Modelle. Exporte: Top-5-Raster, zwei kompakte Top-1-Paare, Tabelle, Attributauswertung und nach echter Bewertung Hit@5-PDF/PNG. Englisch ist ein separates Experiment. Batchgröße begrenzt nur den Speicherbedarf. Frühere Teilordner- und Vollbestands-Versuche bleiben erhalten.

Die bisherige breitere Q01–Q12-Retrievalmatrix mit Teilmengen, Prompt-Ensembles und geometrischem Re-Ranking bleibt separat in `evaluation/scripts/retrieval_matrix.py` erhalten. Ihre bisherigen Resultate und Bewertungswerkzeuge gemäß [MANUAL_REVIEW.md](evaluation/MANUAL_REVIEW.md) bleiben erhalten und werden nicht mit den P01–P10-Poster-Ergebnissen vermischt.

Bei der Referenzstudie werden das Zielbild und nahe dHash-Duplikate vor der Suche ausgeschlossen. Die Kandidaten werden separat exportiert. Genau eines dieser Bilder im Studio laden, menschlich korrigieren, Sitzung exportieren und den ZIP-Pfad in der Referenzzelle eintragen. Der Code prüft, ob der gewählte Start zu den dokumentierten Kandidaten gehört. Die Referenz steuert weder Änderungen noch Variantenwahl. dHash ist ein konservativer Duplikatfilter und ersetzt keine Identitätsprüfung.

## 3. Optionale zusätzliche Qualitätsprüfung

Standardmäßig läuft die ressourcenschonende Landmarken-/Pose-/Schärfe-/Belichtungsprüfung. Neu verfügbar sind unabhängige Handüberlappung und FACER-Sichtbarkeitsproxies. Sie sind opt-in, weil zusätzliche Gewichte/RAM benötigt werden.

```powershell
.venv/Scripts/python.exe -m src.data_pipeline prepare --root "../data" --output .cache/ffhq --hand-model "PFAD/hand_landmarker.task" --config evaluation/configs/quality-with-occlusions.example.json
```

Das Handmodell kommt aus der [offiziellen MediaPipe-Hand-Landmarker-Anleitung](https://developers.google.com/edge/api/mediapipe/python/mp/tasks/vision/HandLandmarker). Modell-Datei: `https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task`. Der Import lädt es nicht selbst herunter. In Colab kannst du es nach bewusster Entscheidung einmal mit `urllib.request.urlretrieve(URL, DEIN_MODELLPFAD)` bereitstellen. Seine tatsächliche SHA-256 wird anschließend gespeichert. FACER benötigt die bereits im Modellinventar genannten RetinaFace-/CelebM-Gewichte im Torch-Hub-Cache. Bei fehlenden Gewichten bricht die optionale Prüfung kontrolliert ab, statt alle Bilder als beschädigt abzulehnen.

Im Import-Notebook kannst du dieselbe Konfiguration direkt an `prepare(DATA_ROOT, CACHE/'ffhq', config=...)` übergeben, einschließlich `hand_model` als absolutem Pfad. Die Config-/Code-/Handmodellversion ist Teil der Cacheidentität. Andere Filterparameter müssen ebenfalls die erneute Prüfung auslösen. Unveränderte Bilder mit unveränderter Konfiguration bleiben im Cache.

Eine erkannte Hand neben dem Gesicht ist kein Ausschlussgrund: Entscheidend ist ihre tatsächliche geometrische Überlappung mit Gesicht, Augen, Nase oder Mund. Die Handhülle kann Fingerzwischenräume überschätzen. FACER misst unter anderem semantische Sichtbarkeit und Haarüberdeckung; klare Brille/Sonnenbrille, beliebige Objekte und Gesichtsmasken werden dadurch nicht zuverlässig unterschieden. `require_occlusion_check=true` hält solche Fälle zur Sichtkontrolle offen. Blendshape-Scores ergänzen eine konfigurierbare Präferenz für neutralen Ausdruck; sie sind keine kalibrierten Wahrscheinlichkeiten.

## 4. Wenn etwas hakt

**Studio zeigt nur `Nur Zugriff über localhost erlaubt`:** Diese Ausgabe ersetzt die erwartete Browseroberfläche; es fehlt kein manuell zu suchender Verbindungslink. Der Colab-Proxy kann den HTTP-Host verändern. Das aktualisierte finale Notebook öffnet deshalb ein Iframe mit genau der ermittelten Proxy-Adresse und einem zufälligen Sitzungsschlüssel, der als sicheres HttpOnly-Cookie weitergegeben wird. Lokale Starts behalten ihre Hostprüfung; Proxy-Schreibzugriffe behalten Origin- und X-Workbench-Prüfung. Die aktualisierte Notebook-Datei verwenden; die geöffnete alte Colab-Kopie übernimmt Quelländerungen nicht automatisch. Tatsächlicher Proxy-/Cookie-Betrieb in Colab bleibt durch den Nutzer zu bestätigen.

**Modelle verbinden:** Im finalen Notebook sind keine separaten Qwen-/SDXL-Dienstlinks nötig. `USE_QWEN=True` aktiviert Qwen; `PRELOAD_MODELS=True` lädt Qwen und SDXL bereits vor dem Studio. Bei fehlenden Gewichten Downloadflag bewusst einschalten. Bei `PRELOAD_MODELS=False` werden sie erst beim jeweiligen Auftrag exklusiv geladen. Die sichtbare Oberfläche erscheint unter der Studiozelle; ein funktionierendes Iframe allein beweist noch keine erfolgreiche Modellinferenz.

**`credential propagation was unsuccessful` beim Drive-Mount:** Die Google-Anmeldung ist vor dem Paket-/Modellstart fehlgeschlagen. Derselbe Fehler ist im [Colab-Issue-Tracker](https://github.com/googlecolab/colabtools/issues/6254) gemeldet; der Traceback allein unterscheidet Browser-/Kontoprobleme nicht von einer Störung bei Google. Für den unmittelbaren Funktionstest `USE_DRIVE=False` setzen und die Setupzelle erneut ausführen. Die zusätzliche Uploadzelle nimmt eine kleine Auswahl eigener Bilder direkt entgegen. Dafür ist kein Drive-Mount erforderlich. Ergebnisse anschließend herunterladen, weil sie in diesem Modus nur in der temporären Laufzeit liegen. Keine automatische Umschaltung auf einen anderen Speicherort bei Anmeldefehlern.

| Meldung / Problem | Konkreter nächster Schritt |
|---|---|
| Python 3.13 | Laufzeitversion auf Python 3.12 wechseln, frisch verbinden |
| Gewichte fehlen, kein Download | vorhandenen Cache eintragen oder Downloadflag bewusst einschalten |
| Qwen-Cache zu klein | `MODEL_CACHE_ROOT` auf einen ausreichend großen Laufzeit-/Privatcache legen |
| GPU-Speicher erschöpft | laufenden Auftrag beenden, `model_pool.close()`, erneut versuchen; ggf. kleineres Profil / größere GPU |
| Keine akzeptierten Bilder | Kontaktbögen/CSV prüfen, sichere Fälle in `overrides.csv` freigeben; Rootpfad kontrollieren |
| Quellpaket / Modellindex nicht kompatibel | keine gemischten importierten Snapshots; frische Laufzeit und Notebook neu von oben ausführen |
| Textmodell/Indexversion verschieden | Indexzelle mit denselben Paketen erneut ausführen; verschiedene Versionen bleiben getrennt |
| Studio reagiert nach Laufzeitverlust nicht | Studiozelle neu ausführen und das neu angezeigte Iframe verwenden |
| Maske/Kontur falsch | verwerfen; geeignetes Bild wählen oder vorhandene manuelle Maskenwerkzeuge verwenden |
| FLUX-Zugriff fehlt | Modellbedingungen im eigenen HF-Konto erfüllen und dort anmelden; niemals Tokens im Repository speichern |

Die neuen GPU-/Proxy-/Modellläufe führst du aus. Lokal werden Syntax, eingebettete Quellen, Verträge und kritische Zustandsregeln geprüft; daraus werden keine neuen Modellqualitätswerte abgeleitet.
