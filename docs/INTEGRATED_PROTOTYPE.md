# Gesichter Studio – integrierter Prototyp auf localhost

Branch: `feature/integrated-prototype`. Bestandsaufnahme und Quellen:
[Integrationsplan](INTEGRATED_PROTOTYPE_PLAN.md).

## Start

**Windows: `start_studio.cmd` im Projektordner doppelklicken.** Alternativ:

```powershell
.venv/Scripts/python.exe -m src.integrated_prototype
```

Der Browser öffnet **http://localhost:8766** automatisch. Das Startfenster
während der Nutzung offen lassen; mit Strg+C beenden. Ist der Port belegt:

```powershell
.venv/Scripts/python.exe -m src.integrated_prototype --port 8767
```

Die helle Oberfläche bietet Bildauswahl/Drag-and-drop, Original und aktuellen
Stand, Differenzansicht, Textdialog, angewendete Transformationen, Undo/Redo/Reset,
Maskenprüfung und PNG-/JSON-Export. Technische Details bleiben eingeklappt.
**Lieber direkt auswählen?** öffnet die bisherigen Geometrie-, Farb- und
Bartoperationen ohne Sprachinterpretation. Geometrie und Farbe benötigen keinen
Colab-Dienst; Bartgenerierung benötigt weiterhin SDXL.

## Nasen- und Ohrbearbeitung

Nase → Länge im Bild → Verringern verwendet kleine/mittlere/starke Verkürzung
von 4/8/12 Prozent statt der allgemeinen 8/16/24 Prozent. Absolute Werte im
Warping-Editor behalten ihre Bedeutung. Die automatische Nasenannotation enthält
die äußere Lippenkontur als Schutzpolygon: Das Warping hält deren Pixel fest und
blendet die Verschiebung am Rand weich aus. Die Sicherheitsbegrenzung des
Warpings kann die tatsächlich wirksame Änderung weiter reduzieren.

Ohren sind unter **Lieber direkt auswählen? → Geometrie → Ohren** erreichbar,
einschließlich Größe, Breite, Länge, Läppchen und Seitenwahl. Auch der bestehende
Qwen-Vertrag unterstützt Ohren. MediaPipe bestimmt das Gesicht, FaRL die sichtbaren
Ohrkonturen auf dem aktuellen Arbeitsbild. Die violetten Konturen und Punkte
vor der Anwendung prüfen und bestätigen; bei falscher Erkennung abbrechen.
Das sind geometrische Schätzungen, keine anatomisch trainierten Ohrlandmarken.
Verdeckte oder nicht erkannte Ohren werden nicht ergänzt. Der erste Aufruf kann
Segmentierungsgewichte laden. Undo/Redo, Differenz und Export gelten wie bisher.

## Colab verbinden

1. `notebooks/integrated_prototype.ipynb` in Colab hochladen.
2. Unter **Laufzeit → Laufzeittyp ändern** eine GPU und die
   **Laufzeitversion 2026.07 (Python 3.12)** wählen.
3. Die Zellen ausführen. Qwen lädt in der Modellzelle; SDXL wird erst beim
   ersten Bildauftrag geladen. Anschließend werden zwei Dienste und Tunnel gestartet.
4. Lokal **Colab verbinden** öffnen und die beiden ausgegebenen Dienst-Adressen
   samt Verbindungscodes eintragen.
5. Lokal ein Bild auswählen, Wunsch senden oder direkt auswählen. Farb- und
   Inpainting-Masken vor Anwendung visuell bestätigen.

Die Oberfläche bleibt im lokalen Browser. Das Notebook enthält einen
SHA-256-geprüften Quellcode-Snapshot und stellt die bestehenden authentifizierten
GPU-Dienste bereit. **FACER, MediaPipe und Bartsegmentierung werden in diesem
Dienstnotebook nicht installiert.** Segmentierung und Warping verwenden die
lokale Umgebung; der gemeldete FACER-Build entfällt damit im GPU-Setup.
Qwen-Paketpins und Modellrevision bleiben erhalten; Colabs vorinstalliertes
CUDA-PyTorch bleibt bestehen. Weitere Pakete besitzen Versionsbereiche:
kein vollständiger Colab-Lockfile und kein ausgeführter Clean-Install-Test.

Für die extern erreichbaren GPU-Dienste eine dafür geeignete Laufzeit verwenden;
siehe [Colab-Nutzungsgrenzen](https://research.google.com/colaboratory/faq.html).
Bei Cloudflare-Provisionierungslimits keine schnellen Wiederholungen.
Die bisherigen Dienstnotebooks dokumentieren den alternativen ngrok-Weg.
Nach einem Laufzeitneustart neue Adressen/Codes verbinden. Codes nicht weitergeben.

Beide Modelle teilen GPU-Speicher. Qwen prüft mindestens 14 GiB Gesamtspeicher,
12 GiB frei vor dem Laden und 35 GiB freien Cache für noch nicht vorhandene
Gewichte. SDXL benötigt zusätzlichen Speicher und verwendet CPU-Offload.
Der gemeinsame Bedarf ist noch nicht praktisch gemessen, insbesondere ist kein
erfolgreicher T4-Lauf nachgewiesen. Alternativ die bestehenden Notebooks
`notebooks/appearance/face_actions_qwen.ipynb` und
`notebooks/appearance/appearance_gpu_service.ipynb` in getrennten geeigneten
Laufzeiten starten und deren Verbindungen eintragen. Der ältere reine
Warping-Qwen-Dienst ist inkompatibel mit dem gemeinsamen Auftragsvertrag.

Nur Text geht an Qwen. Bei Inpainting werden aktuelles Bild, freigegebene Maske
und Bildauftrag an SDXL übertragen. Geometrie und Farbe bleiben lokal. Codes
bleiben im Serverprozess und werden nicht in Bildprotokolle oder Browser-Storage
geschrieben. Erfolgreiche Schritte liegen unter `.cache/integrated_browser`.
PNG und JSON lassen sich direkt im lokalen Browser herunterladen.

## Lokale Einrichtung, falls erforderlich

Die vorhandene `.venv` verwenden. Für eine neue Umgebung mit Python 3.12 und uv:

```powershell
uv sync --locked
uv run python -m src.landmarks.setup
uv sync --locked --extra beard-segmentation
uv run python -m src.integrated_prototype
```

Die optionale Bartsegmentierung wird für erkannte vorhandene Bärte benötigt.
Erstinstallation/Modellprovisionierung benötigt Netzwerkzugriff. Die lokale
Landmarkenumgebung ist auf Python `>=3.12,<3.13` begrenzt. Das GPU-Notebook
prüft ebenfalls Python 3.12 und zeigt ausführliche pip-Fehler an.
[Colabs Laufzeitversionsübersicht](https://research.google.com/colaboratory/runtime-version-faq.html)
führt 2026.07 mit Python 3.12.13 auf.

## Architektur und Quellen

`browser.py` stellt den Loopback-Server und eine asynchrone Auftragswarteschlange
bereit. Die HTML/CSS/JavaScript-Oberfläche liegt unter
`src/integrated_prototype/static`. Kein Node-/Frontend-Build und keine neuen
lokalen Webabhängigkeiten. Host-/Origin-Prüfung und eigener Request-Header
begrenzen schreibende Zugriffe auf die lokale Oberfläche. Parallelaufträge und
veraltete Bildrevisionen werden abgewiesen. Die Maskenfreigabe gilt zusätzlich
nur für den konkret vorbereiteten Auftrag, auch wenn die Bildrevision gleich bleibt.

`IntegratedSession` verwaltet Bildrevisionen, Dialog, vorbereitete Aufträge,
Undo/Redo/Reset und Export. `face_actions` interpretiert und validiert die
strukturierten Einzelaufträge; `plan_for` wählt das Werkzeug und dessen bisherige
Parameter. `ExistingTools` verbindet Landmarken, bestehendes Warping,
Maskenerkennung und Inpainting. Alle Verfahren lesen denselben aktuellen
Bildstand. Ausführung und Validierung erfolgen vor dem Eintragen in den
Verlauf; Fehler behalten das bisherige Bild. Eine neue Änderung nach Undo
verwirft den Redo-Zweig. Reset verschiebt den Cursor zum Original.

| Verfahren | Bestehende Quelle | Zugang |
|---|---|---|
| Geometrie, Reglerstufen und Begrenzung | `src/llm_edit/runner.py`, `src/warping` | Text oder direkte Auswahl für sieben automatisch annotierbare Merkmale |
| Weitere Geometrieeditoren | dieselben Quellen | Python: `prepare(decision, recipes=[Path(...)])`, bildgebundene Rezepte |
| Haar-, Bart-, Irisfarbe und Helligkeit einschließlich Haut | `src/appearance/colors.py`, `src/face_actions/plans.py` | Text oder direkte Auswahl |
| Iris-, FACER- und Bartmasken | `src/appearance/masks.py`, `beard.py` | Vorbereitung auf aktuellem Bild; Prüfung erforderlich |
| Bart hinzufügen/entfernen | `src/appearance/inpainting.py`, `packages.py`, `diagnostics.py` | Bestehender SDXL-Transport, Diagnose und Überblendung |
| Manuelle Frisuren-/Brillen-/freie Inpainting-Aufträge | dieselben Quellen | Python-Schnittstelle oder ältere optionale Widgetoberfläche mit eigener Maske |
| Natürliche Sprache und JSON | `src/face_actions/remote.py`, `contract.py`, `plans.py` | Gemeinsamer Qwen-Vertrag, ein Auftrag je Entscheidung |

`prepare_colab.py` baut beide reproduzierbaren Notebook-Snapshots:

```powershell
.venv/Scripts/python.exe -m src.integrated_prototype.prepare_colab
```

Die ältere Colab-Widgetoberfläche bleibt in `notebooks/integrated_colab_ui.ipynb`
erhalten. Sie ist nicht mehr der primäre Einstieg. Ihr direkter Modelladapter
und wiederverwendeter Landmarkendetektor liegen in `colab_runtime.py`.
Eine spätere Gesichtsauswahl kann `session.load(bytes)` verwenden; ein anderer
Dialog kann einen Interpreter mit `interpret(text) -> (decision, details)` bereitstellen.

## Prüfungen und Grenzen

```powershell
.venv/Scripts/python.exe -m unittest tests.test_integrated_browser tests.test_integrated_colab tests.test_integrated_prototype tests.test_llm_edit tests.test_appearance tests.test_face_actions tests.test_appearance_inpainting tests.test_browser_app tests.test_inpainting_diagnostics tests.test_beard_segmentation -q
```

Sechs neue Browser-Vertragstests prüfen HTTP-Upload, echte CIELAB-Farbe,
Maskenvorschau und Freigabe, Historie, PNG-/JSON-Download, Auftrags- und
Revisionsbindung, Parallelzugriff, kontrollierte Rückfragen, Tokenvertraulichkeit
sowie Host-/Origin-Abweisung. Browser-Screenshots wurden mit lokalem Edge erstellt.
Die bisherigen Integrationstests prüfen reales synthetisches Nasenwarping,
Farbe und deren Sequenzen, Pixelschutz, Undo/Redo/Reset, Fehleratomarität und
Export. Der SDXL-Adapter wird mit einer Ersatzpipeline auf CPU geprüft; das
ist keine echte Diffusion. Colab-Tests prüfen Snapshotintegrität, Syntax,
verzögertes Laden und Widgetkonstruktion in einem frischen Prozess. Die neue
Dienstnotebook-Installation enthält keine lokalen Segmentierungspakete.

Abschließender gemeinsamer Lauf: **94 Tests erfolgreich**. Die Colab-Modelle
und Tunnel wurden dabei nicht real ausgeführt.

- Mehrere unabhängige Änderungen werden zunächst geklärt. Keine automatische
  Zerlegung und keine neu gemessene Qwen-Sprachqualität.
- Kein neuer echter GPU-/Tunnel-Lauf, keine echte Diffusion oder fotografische
  Qualitätsbewertung. Lokales CUDA ist nicht verfügbar.
- Maskenprüfung beweist keine Segmentierungsqualität. Änderungen innerhalb
  derselben Maske können vorherige Effekte überdecken. Kein Masken-Zeicheneditor
  in der neuen Browseroberfläche.
- Die aktive Sitzung liegt im Speicher. Serverneustart verliert den Verlauf;
  PNG/JSON und erfolgreiche Laufartefakte bleiben als Dateien erhalten.
- Der vollständige frühere Warping-Dialog für relative Folgeanweisungen und
  experimentelle Haar-/Konturwerkzeuge sind nicht in den Hauptdialog migriert.
