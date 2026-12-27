# Gesichter Studio – Schnellstart

Für den **gesamten Ablauf direkt in Colab** zuerst [COLAB_START_HERE.md](COLAB_START_HERE.md) lesen und `notebooks/final_workflow_colab.ipynb` öffnen. Damit benötigt der Laptop keine großen Modelle. Der [erneute Masterprompt-Abgleich](MASTERPROMPT_CHECKLIST.md) zeigt die Implementierungen und die getrennt ausstehende Modellabnahme.

## Frisch einrichten und starten

Git, Python 3.12 und [uv](https://docs.astral.sh/uv/) installieren. Anschließend
das Repository klonen und im Projektordner die Umgebung einrichten:

```sh
git clone https://github.com/0-alex-01/Composite-Sketching.git
cd Composite-Sketching
uv sync --locked --python 3.12
uv run --no-sync python -m src.landmarks.setup
uv run --no-sync python -m src.integrated_prototype
```

Die Erstinstallation benötigt Internetzugang. Das Landmarken-Setup installiert
MediaPipe in einer separaten Umgebung und lädt das offizielle Gesichtsmodell.
Der Basiseinstieg benötigt weder Qwen noch generative Modelle. Ein eigenes,
möglichst frontales Gesichtsbild direkt im Studio hochladen; dafür ist kein
vorbereiteter Bildbestand erforderlich.

Nach der Einrichtung unter Windows erneut starten:

```powershell
.venv/Scripts/python.exe -m src.integrated_prototype
```

Oder `start_studio.cmd` doppelklicken. Adresse: **http://localhost:8766**. Ein eigener Port ist mit `--port 8767` möglich. Geprüft: lokaler Edge-Browser, Desktop und 390-px-Mobilansicht.

## Bildbestand und späterer Import

Die folgenden Pfade sind Beispiele für einen **eigenen, separat bereitgestellten
Bildbestand**. Ein vollständiger FFHQ-Bestand, vorbereitete Indizes und lokale
Caches gehören nicht zum frischen Klon. Eigene Bilder können beispielsweise eine
Ebene über dem Repository unter `../data/05000/` abgelegt werden.

Erste und weitere Teilordner für denselben Cache auf derselben Ebene ablegen,
z. B. `../data/05000/`, `../data/06000/`, `../data/07000/`. Danach ausführen:

```powershell
.venv/Scripts/python.exe -m src.data_pipeline prepare --root "../data" --output .cache/ffhq
```

Für parallele Prüfung: `--workers auto --batch-size 32 --checkpoint-every 100` ergänzen. Auto berücksichtigt CPU/RAM; die Batchgröße begrenzt wartende Aufträge und ist keine Bilder/s-Angabe. Die Fortschrittsausgabe nennt den gemessenen Durchsatz und Cachetreffer. Laufende Prüfungen desselben Caches vor einem neuen Lauf stoppen. Die Leistungsoptionen ändern keine Filterentscheidung; unveränderte gespeicherte Ergebnisse bleiben gültig.

Optionale Hand-/FACER-Prüfungen sind mit `--hand-model PFAD` bzw. `--segment-occlusions` verfügbar. Beispiel und Grenzen: [Colab-Anleitung](COLAB_START_HERE.md#3-optionale-zusätzliche-qualitätsprüfung). Die zusätzliche Ausdruckspräferenz ist über `max_expression` konfigurierbar. Eine neue Filterversion prüft betroffene Bilder einmal neu; danach greift wieder der inkrementelle Cache.

Unveränderte Bilder werden wiederverwendet; neue/geänderte Bilder werden geprüft. Ein abgebrochener Lauf setzt anhand von SQLite fort. Nach den beiden realen kleinen Teilmengen wurden zusätzlich vier neue Bilder und eine geänderte **Testkopie** erkannt; drei unveränderte blieben im Cache. Ein weiterer Lauf prüfte keines der acht Bilder erneut.

Falls du stattdessen einen eigenständigen Ordner `daten/` im Repository verwenden möchtest:

```powershell
.venv/Scripts/python.exe -m src.data_pipeline prepare --root daten --output .cache/ffhq-daten
.venv/Scripts/python.exe -m src.integrated_prototype --prepared .cache/ffhq-daten
```

Ein Cache gehört zu genau einem Root-Pfad. Keine Zusammenführung durch Kopieren von Modellgewichten nötig. Absolute Pfade funktionieren ebenfalls. Unter Linux/Colab `python` statt `.venv/Scripts/python.exe` verwenden.

Ausgaben unter `.cache/ffhq/`: `manifest.json`, `manifest.sqlite`, `accepted.csv`, `rejected.csv`, `review.csv`, Kontaktbögen `*-contact.png`, `statistics.json`, historische Laufstatistiken in `runs/`. Neue Filtereinträge speichern die gemessenen Qualitätswerte und normierten Gesichtsverhältnisse ohne vollständige Landmarkenliste. Alte SQLite-Einträge mit Rohpunkten bleiben kompatibel. `statistics.json` enthält zusätzlich Durchsatz, tatsächliche Prozesszahl und Review-Gründe.

Manuelle Korrektur: `.cache/ffhq/overrides.csv` mit den Spalten `id,status,reason` anlegen, die Bild-ID aus einer der CSV-Listen übernehmen und erneut importieren. Erlaubte Statuswerte: `accepted`, `review`, `rejected`.

```csv
id,status,reason
HIER_DIE_BILD_ID,accepted,Nach Sichtprüfung geeignet
```

Grenzwerte können als JSON-Datei mit `--config PFAD` übergeben werden. `--limit 8` ist für Stichproben gedacht; `--rebuild` erzwingt eine neue Prüfung. Pose/Schärfe/Augen/Mund werden gemessen. Hände, Sonnenbrillen, Masken und Haarverdeckungen werden derzeit **nicht zuverlässig automatisch geprüft**. Kontaktbögen und unsichere Fälle daher sichten. Mit `require_occlusion_check: true` bleiben solche Fälle ausdrücklich zur Prüfung offen.

## Semantische Startbildsuche

Für die semantische Suche sind passende Text-Bild-Gewichte und ein vorbereiteter
Index erforderlich. Ohne diese lässt sich der geprüfte Bildbestand manuell
anzeigen; diese Galerie ist keine Ähnlichkeitssuche.

Bei vorhandenen passenden Gewichten und ausreichend freiem RAM:

```powershell
.venv/Scripts/python.exe -m src.data_pipeline embed --prepared .cache/ffhq --output .cache/ffhq-index --model siglip2 --batch-size 4
```

Dieser Befehl lädt standardmäßig nichts herunter. `siglip2` verwendet `google/siglip2-base-patch16-224`; `hf-clip` verwendet `openai/clip-vit-base-patch32`. Modellrevision, Tokenizer und Bildvorverarbeitung bilden getrennte Index-Identitäten. Nach weiteren Bildern erst `prepare`, dann denselben `embed`-Befehl wiederholen. Unveränderte Vektoren werden wiederverwendet. `--include-review` ist eine explizite experimentelle Erweiterung des Bestandes.

Für die vorhandene 8-GB-Maschine wird **Colab empfohlen**, solange andere Anwendungen nur etwa 1 GB RAM frei lassen:

Der einfachste gemeinsame Weg ist inzwischen `final_workflow_colab.ipynb`; die folgenden Schritte bleiben für die getrennte lokale Oberfläche verfügbar.

1. `notebooks/ffhq_incremental_colab.ipynb` öffnen, privaten Datenpfad einstellen und Import ausführen.
2. `ALLOW_MODEL_DOWNLOAD` nur bei bewusst gewünschter Erstinstallation und geeigneter Hardware aktivieren. Vorhandene Gewichte werden direkt aus dem HF-Cache genutzt.
3. Optional den authentifizierten Suchdienst starten und im Studio unter **Colab verbinden → Startbilder suchen** verbinden. Dann geht nur die Beschreibung an den Suchdienst; das gewählte Original wird lokal geladen. Dieser echte Colab-/Tunnel-Lauf ist noch offen.
4. Qwen und SDXL in separaten geeigneten Laufzeiten betreiben, damit die Modelle nicht gleichzeitig denselben kleinen GPU-Speicher belegen.

Ein in Colab erstellter Index kann ohne Bilder/Gewichte lokal übernommen und geprüft werden:

```powershell
.venv/Scripts/python.exe -m src.data_pipeline rebind --index .cache/ffhq-index --root "../data"
```

Ein lokaler Index allein ersetzt keinen Textencoder. Bei zu wenig lokalem RAM den Colab-Suchdienst verwenden.

## Bearbeiten und speichern

**Bildbestand ansehen → Startbild wählen** oder ein eigenes Bild hochladen. Beispielsweise:

- „Die Nase etwas breiter.“
- „Die Lippen etwas voller.“
- „Der Kiefer etwas markanter.“
- „Mach das wieder rückgängig.“ / „Wiederholen.“

Eindeutige deutsche Grundoperationen funktionieren regelbasiert ohne LLM. Die lokale Steuerung ist begrenzt und wird im Bericht getrennt von Qwen bewertet. Direkte Auswahl ist ebenfalls verfügbar. Mehrteilige eindeutig validierte Grundwünsche werden nacheinander ausgeführt; unklare Kombinationen werden geklärt.

Für anspruchsvollere Sprache `notebooks/appearance/face_actions_qwen.ipynb` verwenden und den Textdienst verbinden. Die aktuelle Vertrags-/Promptversion ist `face-actions-v1.2`; der historische 19/20-Bericht betrifft v1.1. Eine neue Qwen-Messung mit dem erweiterten Vertrag steht aus. `--local-qwen` aktiviert optional das vorhandene kleine GGUF-Modell; bei zu wenig freiem RAM wird die Inferenz abgewiesen.

Bei generativen Bartänderungen: SDXL über `notebooks/appearance/appearance_gpu_service.ipynb` verbinden, Maske prüfen, **3 oder 5 Varianten** wählen, erzeugen und genau eine übernehmen. Verwerfen verändert das bestätigte Bild nicht. Abbrechen beendet die Serie nach der laufenden Variante. Eine Übernahme ist ein Undo-Schritt. Echte SDXL-Erzeugung wurde in diesem Lauf nicht ausgeführt.

PNG über **Bild speichern** herunterladen. Unter Entwickleransicht gibt es JSON und ein **Sitzungs-ZIP mit Zwischenbildern, Masken, Geometriefeldern und Protokoll**. Der aktive Verlauf liegt im Speicher; vor Serverneustart exportieren. Eine automatische Wiederherstellung nach Prozessende ist nicht implementiert.

## Evaluation und Poster

Die drei Testbilder in `evaluation/config.json` ändern. Voreinstellung: 05026, 05000, 05002 als vorläufige technische Auswahl.

```powershell
.venv/Scripts/python.exe evaluation/scripts/incremental_check.py
.venv/Scripts/python.exe evaluation/scripts/geometry_evaluation.py
.venv/Scripts/python.exe evaluation/scripts/method_comparison.py
.venv/Scripts/python.exe evaluation/scripts/language_evaluation.py --backend rules
.venv/Scripts/python.exe evaluation/scripts/sequence_evaluation.py
.venv/Scripts/python.exe evaluation/scripts/language_evaluation.py --backend qwen-small
.venv/Scripts/python.exe evaluation/scripts/retrieval_evaluation.py --index .cache/ffhq-index
.venv/Scripts/python.exe -m unittest discover -s tests -q
```

Ergebnisse: `evaluation/results/`; echte Browser-Nachweise zusätzlich `.cache/final-validation/`. Wissenschaftliche Einordnung und empfohlene PNG/PDF-Abbildungen: [POSTER_RESULTS.md](evaluation/reports/POSTER_RESULTS.md). Nicht ausgeführte Modelle und fehlende Relevanzurteile bleiben offen. Bewertungsregeln: [MANUAL_REVIEW.md](evaluation/MANUAL_REVIEW.md).

GPU-Vergleiche: `evaluation/notebooks/qwen_comparison_colab.ipynb` und `methods_comparison_colab.ipynb`. Sie enthalten Quellcode-Snapshots und Textfälle, keine privaten Bilder/Gewichte. Notebook-Syntax und Snapshotintegrität werden geprüft; Installation und GPU-Inferenz müssen in Colab noch ausgeführt werden.

Referenzfallstudie, nach vorbereitetem Suchindex:

```powershell
.venv/Scripts/python.exe evaluation/scripts/reference_evaluation.py --reference "PFAD/ZIEL.png" --description "Deutsche Personenbeschreibung" --index .cache/ffhq-index
```

Mit `--session PFAD/ZUR/SITZUNG.zip` nach menschlicher Startwahl/Bearbeitung ergänzen. Das Referenzbild wird nur für Ausschluss und Evaluation verwendet.

## Einrichtung und Diagnose

Für zusätzliche lokale Qwen-GGUF-Inferenz und automatische Bartsegmentierung
können die optionalen Pakete installiert werden. Anders als ein Trockenlauf
verändert `uv sync` die Umgebung; die Modellgewichte müssen separat eingerichtet
werden. Für den Basiseinstieg genügen die Befehle oben.

```powershell
uv --cache-dir .cache/uv sync --locked --extra local-llm --extra beard-segmentation
.venv/Scripts/python.exe -m src.landmarks.setup
.venv/Scripts/python.exe -m src.runtime_audit --verify-checksums
```

Die Erstinstallation benötigt Paketnetzwerk; das Landmarken-Setup provisioniert ausdrücklich das kleine MediaPipe-Modell. Große Gewichte werden vom Studio nicht ungefragt geladen. Cache-/Hardwareübersicht: `.cache/final-validation/runtime.json` und [MODEL_INVENTORY.md](evaluation/reports/MODEL_INVENTORY.md).

Bei Speicherfehlern andere Anwendungen schließen oder Colab verwenden. Die Bildauflösung wird nicht heimlich reduziert. Bei falschen/verdeckt erkannten Konturen abbrechen und ein geeigneteres Bild wählen. Für fehlende semantische Gewichte erscheint ein verständlicher Hinweis; die manuelle Galerie und geometrische Bearbeitung bleiben nutzbar.
