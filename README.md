# Composite-Sketching – Interaktives Phantombild-Studio

Ein Forschungsprototyp zur schrittweisen Erstellung von Phantombildern: Aus einer
Personenbeschreibung wird ein passendes Startbild gesucht, anschließend werden
Gesichtsmerkmale über deutsche Textanweisungen oder direkte Regler verändert.
Das Projekt entstand im Modul **Advances in Intelligent Systems**.

**Ablauf:** Startbild auswählen → Änderung beschreiben → Ergebnis prüfen → weiterbearbeiten oder exportieren.

## Was lässt sich ausprobieren?

- **Geometrie:** etwa Nase, Lippen und Augen durch landmarkenbasiertes 2D-Warping verändern.
- **Aussehen:** Farben mit geprüften Masken anpassen; Haare und Bart optional generativ bearbeiten.
- **Interaktion:** Original und Ergebnis vergleichen, Änderungen rückgängig machen und PNG oder Sitzungs-ZIP exportieren.
- **Modellvergleich:** Notebooks für Text-Bild-Suche, Qwen-Sprachsteuerung und verschiedene Bildbearbeitungsmethoden.

## Voraussetzungen

Für den lokalen Einstieg: **Git, Python 3.12, [uv](https://docs.astral.sh/uv/)**
und ein aktueller Browser. Die Erstinstallation benötigt Internetzugang für
Pakete und Modellgewichte. Die Abhängigkeiten, darunter PyTorch, NumPy, SciPy,
Pillow, FACER, Transformers und Diffusers, stehen in [pyproject.toml](pyproject.toml);
[uv.lock](uv.lock) hält die aufgelösten Versionen fest.

Grundlegendes Warping und die regelbasierte deutsche Steuerung laufen auf der
CPU. Semantische Suche, Qwen und generative Bearbeitung benötigen zusätzliche
Gewichte und passende Ressourcen; für große Modelle sind GPU-Notebooks vorbereitet.

## Lokal starten

Im Terminal ausführen (Windows/PowerShell sowie Linux):

```sh
git clone https://github.com/0-alex-01/Composite-Sketching.git
cd Composite-Sketching
uv sync --locked --python 3.12
uv run --no-sync python -m src.landmarks.setup
uv run --no-sync python -m src.integrated_prototype
```

Das Landmarken-Setup richtet eine separate MediaPipe-Umgebung ein und lädt das
Gesichtsmodell. Das Studio öffnet **http://localhost:8766**. Unter Windows lässt
es sich nach der Einrichtung auch mit `start_studio.cmd` starten. Das Terminal
geöffnet lassen; **Strg+C** beendet den Server.

1. Ein eigenes, möglichst frontales Gesichtsbild hochladen. Für diesen Einstieg ist kein Bildindex nötig.
2. Beispielsweise „Die Nase etwas breiter“ oder „Die Lippen etwas voller“ eingeben; alternativ die direkte Merkmalsauswahl nutzen.
3. Ergebnis und gegebenenfalls Maske prüfen, bei Bedarf rückgängig machen und über **Bild speichern** exportieren.

Für einen eigenen Bildbestand, optionale Modelle und Fehlerbehebung:
[ausführlicher Schnellstart](QUICKSTART.md). Der vollständige Ablauf in Google
Colab beginnt mit [COLAB_START_HERE.md](COLAB_START_HERE.md) und
[final_workflow_colab.ipynb](notebooks/final_workflow_colab.ipynb).
Dort Daten- und Cachepfade sowie Downloadoptionen vor dem Ausführen anpassen.

## Aufbau und Evaluation

| Pfad | Inhalt |
| --- | --- |
| `src/integrated_prototype/` | Gemeinsames Browser-Studio, Dialog und Bearbeitungsverlauf |
| `src/landmarks/`, `src/warping/` | Gesichtspunkte und geometrische Bearbeitung |
| `src/segmentation/`, `src/appearance/` | Masken, Farben und generative Bearbeitung |
| `src/data_pipeline/`, `src/face_retrieval/`, `src/llm_edit/` | Bildimport, Startbildsuche und Sprachsteuerung |
| `notebooks/` | Interaktive Demos und Colab-Workflows |
| `evaluation/` | Testfälle, Modellvergleiche und Ergebnisberichte |
| `tests/` | Automatisierte Tests |
| `docs/` | Architektur, Fähigkeiten und technische Dokumentation |

Vertiefung: [Architektur](docs/FINAL_ARCHITECTURE.md),
[Fähigkeiten und Grenzen](docs/CAPABILITIES.csv),
[Bewertungsverfahren](evaluation/MANUAL_REVIEW.md) und
[Ergebnisübersicht](evaluation/reports/POSTER_RESULTS.md),
[Bildmodellvergleich](evaluation/reports/methods-comparison-20261218/REPORT.md) und
[Sprachmodellvergleich](evaluation/reports/qwen-comparison-20261217/REPORT.md).
Die Tests lassen sich in der eingerichteten Umgebung starten:

```sh
uv run --no-sync python -m unittest discover -s tests -q
```

Automatisierte Schnittstellen- und Geometrietests ersetzen keine Prüfung der
Modellqualität. Der Stand tatsächlich ausgeführter Versuche ist in den
Ergebnisberichten dokumentiert. Das Projekt ist ein experimenteller Prototyp;
Landmarken, Masken und generierte Varianten müssen visuell geprüft werden.

## Lizenz und Zitieren

Der eigene Projektcode steht unter der **[MIT-Lizenz](LICENSE)**. Verwendete
Drittanbieter-Komponenten, Modellgewichte und Bilddatensätze unterliegen ihren
jeweiligen Bedingungen; die MIT-Lizenz erteilt dafür keine zusätzlichen Rechte.
Ein vollständiger FFHQ-Bestand und große Modellgewichte werden nicht mitgeliefert.
Verwendete Modelle und Bezugsquellen sind im
[Modellinventar](evaluation/reports/MODEL_INVENTORY.md) und den jeweiligen
Komponenten-Anleitungen dokumentiert.

Zitiermetadaten stehen in [CITATION.cff](CITATION.cff). Bei Bezug auf ein bestimmtes
Experiment zusätzlich den verwendeten Commit und Ergebnisbericht angeben.
