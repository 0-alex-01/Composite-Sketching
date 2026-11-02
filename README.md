# Composite-Sketching

## Prompt-Ergebnisse vergleichen

Zwei erzeugte Bilder lassen sich ohne Modell-Downloads vergleichen:

```sh
uv run python -m src.compare_images bild_prompt_a.png bild_prompt_b.png --diff data/differenz.png
# Kleine Abweichungen bis einschließlich 3 pro Kanal tolerieren:
uv run python -m src.compare_images bild_prompt_a.png bild_prompt_b.png --threshold 3 --json
# Optional nur einen bearbeiteten Bereich messen (binäre PNG-Maske):
uv run python -m src.compare_images bild_prompt_a.png bild_prompt_b.png --mask nasenmaske.png
```

Die Ausgabe enthält Pixelidentität, den Anteil geänderter Pixel, mittlere und
maximale absolute Abweichung, RMSE und PSNR (höher bedeutet ähnlicher;
bei identischen Bildern unendlich, in JSON `null`). Die Identitätsprüfung bleibt
auch mit Toleranz exakt. Eine Maske wählt alle Graustufenwerte größer null aus.
Die Bilder werden nach EXIF ausgerichtet und müssen gleich groß sein;
Transparenzunterschiede werden ebenfalls berücksichtigt. Das Differenzbild ist
zur Sichtbarkeit automatisch kontrastverstärkt, seine Helligkeit ist deshalb
nicht zwischen verschiedenen Vergleichen vergleichbar.

Das Skript misst Pixeländerungen, keine semantische Ähnlichkeit oder
Prompt-Erfüllung. Für einen aussagekräftigen Prompt-Vergleich dasselbe
Ausgangsbild, dieselbe Maske, denselben Seed und dieselben Modellparameter
verwenden. Verlustfrei als PNG speichern, damit JPEG-Kompression das Ergebnis
nicht verfälscht. Bei kleinen Inpainting-Bereichen empfiehlt sich die Maske,
da der unveränderte Hintergrund sonst den Gesamtwert dominiert.

Gesichtssegmentierung mit Facer/FaRL und Inpainting mit vortrainiertem FLUX Fill.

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
Für FLUX werden englische Prompts empfohlen; deutsche Prompts wurden nicht geprüft.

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

## Inpainting

Für einen interaktiven Colab-Test mit ca. 15 GB VRAM gibt es
[`notebooks/flux_live_colab.ipynb`](notebooks/flux_live_colab.ipynb).
Es kodiert den Prompt mit NF4-T5, gibt beide Textencoder frei und lädt danach
den NF4-Transformer ohne CPU-Offloading. Der Start erfolgt bei 512 Pixeln.
Entscheidungen, Diagnose und Ablauf: [Notebook-README](notebooks/README.md).
Verständlicher Überblick zu Downloads, Cache, Ladephasen und Laufzeiten:
[FLUX verstehen](notebooks/README_FLUX_VERSTEHEN.md).
Das Notebook enthält Installation, verdeckte Token-Eingabe, Maskenvorschau,
wiederholbare Prompt-Durchläufe sowie Ergebnisexport. Ein echter GPU-Lauf wurde
in der lokalen CPU-Umgebung nicht geprüft; CPU-RAM und VRAM müssen ausreichen.

Vor dem Start das Transferpaket mit dem aktuellen lokalen Code erzeugen:

```sh
python -m src.inpainting.prepare_colab_bundle
```

Notebook öffnen, Colab-GPU-Kernel verbinden und die Zellen von oben nach unten
ausführen. Im Upload-Widget `notebooks/flux_colab_inputs.zip` auswählen. Dieses
generierte ZIP enthält Utility-Code, Beispielbild und gespeicherte Maske und wird
nicht eingecheckt. Eigene Eingaben können beim Packen über `--image` und `--mask`
gewählt werden; die Klassen-IDs werden anschließend im Notebook eingestellt.

`src/inpainting/inpainting_utils.py` lädt gespeicherte `.pt`-Masken und stellt
`FluxInpainter` sowie `plot_comparison(before, after)` bereit. Eine Instanz lädt
`black-forest-labs/FLUX.1-Fill-dev` einmal und kann mehrere Bilder bearbeiten.
Verwendet wird die offizielle
[Diffusers FluxFillPipeline](https://huggingface.co/docs/diffusers/api/pipelines/flux).
Das Modell benötigt viel RAM/VRAM; CUDA wird automatisch gewählt, CPU ist möglich,
aber sehr langsam. Beim ersten Laden sind ein Modelldownload und freigeschalteter
Hugging-Face-Zugriff auf das Modell nötig. `--local-files-only` nutzt nur den Cache.

Das ausführbare Ein-Bild-Beispiel verwendet standardmäßig `05204.png` und
`data/segmentation_masks/05204.pt`. Klassenmasken benötigen `--class-ids` gemäß
`segmenter.parser.label_names`; bei binären Masken (0/1 oder 0/255) entfällt diese
Option. Die Bildgröße muss zur Maske passen. Weiß bezeichnet den zu ersetzenden
Bereich. Außerhalb bleiben die Originalpixel erhalten.

```sh
# Nase: Klasse 10 im hier verwendeten farl/celebm/448-Parser
uv run python -m src.inpainting.test_inpainting --class-ids 10 --prompt "A portrait of the same person with a wider nose, realistic photograph" --show

# Alternativ mit einer zuvor gespeicherten binären Nasenmaske
uv run python -m src.segmentation.nose_binary_mask --image data/segmentation_test/05204.png --output data/segmentation_masks/05204_nose.pt
uv run python -m src.inpainting.test_inpainting --mask data/segmentation_masks/05204_nose.pt --prompt "A portrait of the same person with a wider nose, realistic photograph"
```

Das Beispiel speichert `05204_after.png` und `05204_comparison.png` in
`data/inpainting_results` (mit `--output` änderbar). `--show` öffnet zusätzlich
den Vorher-Nachher-Plot. Gleichnamige Ausgaben werden überschrieben.
Die Tests in `tests/test_inpainting.py` prüfen Masken, Padding, Erhalt der
Originalpixel und das Ein-Bild-Beispiel mit simulierter FLUX-Ausgabe; sie
bewerten keine Modellqualität und benötigen keine Modellgewichte.
