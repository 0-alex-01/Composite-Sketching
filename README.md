# Composite-Sketching

Gesichtssegmentierung mit Facer/FaRL. Dieser Branch enthält kein Inpainting.

Installation: `uv sync` (Python >= 3.12). Beim ersten Laden der Modelle werden
Gewichte heruntergeladen; danach können die lokal gespeicherten Gewichte genutzt werden.

Die allgemeine Schnittstelle liegt in `src/segmentation/segmentation_utils.py`:

```python
from src.segmentation.segmentation_utils import FaceSegmenter, get_feature_mask

segmenter = FaceSegmenter()  # einmal erstellen und für weitere Bilder behalten
labels = segmenter.segment("data/segmentation_test/05204.png")
nase = get_feature_mask(labels, segmenter.parser, "Nase")
auswahl = get_feature_mask(labels, segmenter.parser, ["Nase", "Haare"])
merkmale = segmenter.feature_names  # {Klassen-ID: deutscher Anzeigename}
```

`segment` und `feature_mask` akzeptieren Dateipfade, PIL-Bilder und NumPy-Arrays
(`uint8`, H × W × 3, RGB). PIL-Bilder und Dateien werden nach EXIF ausgerichtet und
in RGB umgewandelt. Die Ausgabe ist ein CPU-Tensor in Originalbildgröße:
Klassenmasken haben Typ `int64`, binäre Merkmalsmasken Typ `uint8` mit 0/1.
Ohne erkanntes Gesicht entsteht eine Hintergrundmaske (Klasse 0). Bei mehreren
Gesichtern werden Vordergrundbereiche vereinigt; bei Überlappung gewinnt das
zuletzt verarbeitete Gesicht. Einzelne Personen werden dabei nicht getrennt.

Für eine GUI das Laden und die Inferenz in einem Worker ausführen. Die Funktionen
öffnen keine Fenster und speichern nichts automatisch. Eine Klassenmaske kann
für wechselnde Merkmalsauswahlen wiederverwendet werden. Ungültige Eingaben und
unbekannte Merkmale lösen Exceptions aus, die eine GUI anzeigen kann.
`save_segmentation_mask(labels, "data/maske.pt")` speichert bei Bedarf explizit.
Die bisherigen Funktionen `load_segmentation_models` und `get_segmentation_mask`
bleiben verfügbar.

Die deutschen Merkmalsnamen sind eine Zuordnung zu den unveränderten Facer-Klassen,
keine Übersetzung freier Prompts. Segmentierung benötigt keine Textprompts.
Eine spätere FLUX-Anbindung muss die Unterstützung deutscher Prompts für die konkret
gewählte Modellversion prüfen; die deutsche Oberfläche bleibt davon unabhängig.

Beispiele aus dem Projektverzeichnis:

```sh
uv run python -m src.segmentation.facial_segmentation_data --image data/segmentation_test/05204.png
uv run python -m src.segmentation.nose_binary_mask --image data/segmentation_test/05204.png
uv run python -m src.segmentation.facial_segmentation_plots
uv run python -m unittest discover -s tests -v
```

Die Tests verwenden kleine simulierte Detektor-/Parser-Ausgaben und benötigen keine
Modell-Downloads. Sie prüfen die Verarbeitung und Schnittstellen, nicht die
Erkennungsqualität des vortrainierten Modells.
