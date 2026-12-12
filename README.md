# Composite-Sketching

## Finalisierter lokaler Prototyp

[**Kompletter Colab-Einstieg**](COLAB_START_HERE.md) · [**Masterprompt-Abgleich**](MASTERPROMPT_CHECKLIST.md) · [Capability-Matrix](docs/CAPABILITIES.csv)

[Schnellstart und späterer FFHQ-Import](QUICKSTART.md) · [Abschlussbericht mit echten Prüfgrenzen](FINAL_REPORT.md) · [Poster-Ergebnisse](evaluation/reports/POSTER_RESULTS.md)

Das gemeinsame Studio verbindet jetzt Startbildauswahl, deutsche Grundsteuerung,
komponiertes Warping, Verlauf und Export. Drei oder fünf generative Kandidaten
werden erst nach Auswahl übernommen. Semantische Such- und generative Modelle
können über vorbereitete Colab-Dienste angebunden werden; ihre echte GPU-Abnahme
steht noch aus. Der vorhandene Bestand liegt unter `../data/05000/`.

Neu: `notebooks/final_workflow_colab.ipynb` startet das echte Browser-Studio direkt
in Colab und verwaltet Retrieval, Qwen und SDXL exklusiv. Zusätzliche Kiefer-/Kinn-/
Wangen-/Stirnkonturen, begrenzte Frisuränderungen und getrennte moderne/Legacy-
Retrievalvergleiche sind implementiert. Die neue GPU-Abnahme übernimmt der Nutzer.

```powershell
.venv/Scripts/python.exe -m src.integrated_prototype
```

## Integriertes Gesichter Studio (localhost)

**`start_studio.cmd` doppelklicken** oder im Projektordner starten:

```powershell
.venv/Scripts/python.exe -m src.integrated_prototype
```

Der Browser öffnet **http://localhost:8766**: helle Oberfläche mit Bildvergleich,
Textdialog, direkter Auswahl für Geometrie/Farbe/Bart, Maskenprüfung,
gemeinsamem Bildverlauf, Undo/Redo/Reset und PNG-Export. Technische Details bleiben
eingeklappt. Geometrie und Farbe laufen lokal; die vorhandenen Qwen-/SDXL-Modelle
werden über **Colab verbinden** angebunden. Das
[zentrale Notebook](notebooks/integrated_prototype.ipynb) stellt die beiden
GPU-Dienste bereit. Die Oberfläche wird im lokalen Browser bedient.

[Einrichtung, Architektur und Prüfgrenzen](docs/INTEGRATED_PROTOTYPE.md).

## Textanweisungen mit LLM und Warping

Die [Browser-Testoberfläche](src/browser_app/README.md) bietet Textwünsche,
manuelle Warping-Regler und eine getrennte
[Experimentierwerkstatt](src/experimental_lab/README.md). Original, Ergebnis und
Differenz stehen nebeneinander; JSON, Intensitätszuordnung und wirksame Geometrie
sind einsehbar. Bilder werden lokal verarbeitet, Qwen3-14B läuft als Textdienst
in [Colab](notebooks/browser_app/browser_llm_service.ipynb).
Der [Dialogkern](src/llm_edit/DIALOG.md) hält offene Rückfragen und den letzten
erfolgreichen Eingriff fest. Textwünsche verändern das aktuelle Ergebnis;
Undo, Zurücksetzen und Abbrechen sind direkt in der Oberfläche verfügbar.

```powershell
.venv/Scripts/python.exe -m src.browser_app
```

Im dritten Bereich lassen sich Ohrkonturen korrigieren, Kinn/Wangen/Stirn mit
Haaransatz-Segmentierung untersuchen sowie drei Inpainting-Seeds vergleichen
und ausdrücklich auswählen. Haar-/Augenbrauenverlängerung kann erkannte
Bestandshaare schützen. Neue Bildfähigkeiten bleiben experimentell und werden
nicht automatisch in den Dialog freigegeben.
[Bedienung, Teststand und Grenzen](src/experimental_lab/README.md),
[recherchierte Modellalternativen](src/experimental_lab/MODELLE_UND_VERGLEICH.md).

Der [interaktive Colab-Prototyp](notebooks/edit_demo/README.md) verbindet
Bild-Upload, Textwunsch, Qwen3-14B, Validierung und Warping direkt im Notebook.
Die Oberfläche liegt separat unter [src/edit_demo](src/edit_demo/README.md).
Das Modell wird wiederverwendet; ein manueller JSON-Transfer entfällt.

Die [LLM-Anbindung](src/llm_edit/README.md) übersetzt deutsche Änderungswünsche
mit einem lokal ausgeführten Qwen-Modell in validierte Warping-Anweisungen.
Einzelne Regler unterstützen leicht, mittel und stark; Bild und bildgebundene
Landmarken werden lokal verarbeitet.
Einrichtung, Startbefehle, Modellwahl und der genaue Teststand stehen in der Anleitung.
Der größere [Qwen3-14B-Vergleich über Google Colab](notebooks/llm_edit/README.md)
erreicht 18/20 korrekte Antworten; zwei erforderliche Rückfragen fehlen weiterhin.
Die [Warping-Anbindung](src/llm_edit/WARPING_ANBINDUNG.md) übernimmt die
exportierte LLM-JSON-Datei lokal und erkennt unterstützte Landmarken automatisch:

```powershell
.venv/Scripts/python.exe -m src.llm_edit --instruction .cache/warping_instruction.json --image data/segmentation_test/05333.png
```

## Automatische Landmarken und Warping

MediaPipe-Erkennung, Kontrollansicht und Export für die vorhandenen Warping-Editoren
liegen im separaten [Landmarken-Bereich](src/landmarks/README.md).

```powershell
.venv/Scripts/python.exe -m src.landmarks
```

Bild auswählen, Schätzpunkte prüfen und den gewünschten Bereich im Warping-Plot
bearbeiten. Hals bleibt vorerst ausgenommen; Ohren werden weiterhin manuell markiert.
Manuelle Editoren: [Warping-Anleitung](src/warping/README.md).

## MaskGAN-Rekonstruktion testen

Der separate [MaskGAN-Testbereich](src/maskgan/README.md) enthält den offiziellen
Originalcode, eine angepasste Inferenz für PyTorch 2.x, Facer-Labelübersetzung
und den Ablauf für einzelne oder mehrere Bilder. Zuerst mit identischen Masken:

```powershell
.venv/Scripts/python.exe -m src.maskgan.run_experiment --image data/segmentation_test/05555.png --seeds 42 123
```

Einrichtung, Gewichte und Entscheidungspunkte: [Anleitung](src/maskgan/README.md).
Änderungen, Probleme und tatsächlicher Prüfstand: [Experimentprotokoll](src/maskgan/EXPERIMENT.md).

## FLUX.1 Kontext ausprobieren

Die neue Kontext-Anbindung liegt unter `src/kontext/`. Das
[Diagnose-Notebook und die dokumentierten Vergleichsentscheidungen](notebooks/flux_kontext/README.md)
verwenden dieselben Seeds wie der FLUX-Fill-Nasentest; die zweite Kontext-Reihe
prüft direkte Editieranweisungen für die Nasenbreite.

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

## Nasenform bearbeiten: Maske und Prompt

FLUX verändert die Bearbeitungsmaske nicht anhand des Prompts. Die Maske bestimmt,
wo Pixel ersetzt werden dürfen; der Prompt beschreibt den gewünschten Bildinhalt.
In `src/inpainting/inpainting_utils.py` setzt `Image.composite` außerhalb der
Maske ausdrücklich die Originalpixel wieder ein. Weiß bedeutet bearbeiten,
Schwarz bedeutet Original erhalten.

**Eine schmalere Nase benötigt deshalb keine schmalere Bearbeitungsmaske.**
Beispiel: Liegen die bisherigen breiten Nasenflügel außerhalb der Maske, bleiben
sie erhalten, auch wenn der Prompt eine schmale Nase verlangt. Für eine stupsigere
Spitze müssen auch die ursprüngliche Spitze und ihre direkte Umgebung bearbeitbar
sein. Eine verkleinerte Maske kann die gewünschte Formänderung daher verhindern.

Die ursprüngliche binäre Nasenmaske erzeugt
`src/segmentation/nose_binary_mask.py` über `get_feature_mask()` in
`src/segmentation/segmentation_utils.py`. Das neue Skript
`src/segmentation/nose_edit_mask.py` erweitert diese Maske durch Dilatation:
Die gesamte ursprüngliche Nase bleibt enthalten, dazu kommt ein einstellbarer
Rand für neue Haut und Übergänge. Es ersetzt den zuvor vorgeschlagenen Ansatz,
die Maske zu verkleinern. Bildgröße und Ausrichtung bleiben erhalten.

```sh
# 1. Binäre Nasenmaske aus dem Originalbild erzeugen
uv run python -m src.segmentation.nose_binary_mask --image data/segmentation_test/05204.png --output data/segmentation_masks/05204_nose.pt

# 2. Bearbeitungsbereich erweitern und als Schwarz-Weiß-PNG kontrollieren
uv run python -m src.segmentation.nose_edit_mask --mask data/segmentation_masks/05204_nose.pt --output data/segmentation_masks/05204_nose_edit.pt --horizontal 8 --vertical 6 --preview data/segmentation_masks/05204_nose_edit.png

# 3. Erweiterte binäre Maske ohne --class-ids verwenden
uv run python -m src.inpainting.test_inpainting --image data/segmentation_test/05204.png --mask data/segmentation_masks/05204_nose_edit.pt --seed 42 --steps 50 --prompt "A realistic portrait of the same person with a narrow nose, a smaller rounded nasal tip and a subtly upturned tip, natural skin texture, consistent lighting" --show
```

Die Standardränder von 8 Pixeln seitlich und 6 Pixeln oben/unten sind Startwerte,
keine ermittelten Optimalwerte. Bei höherer Bildauflösung können größere Ränder
nötig sein. Die Vorschau am Original prüfen: Nasenflügel, Nasenspitze und etwas
angrenzende Haut müssen abgedeckt sein; Augen und Lippen möglichst aussparen.
`--horizontal 0 --vertical 0` übernimmt die ursprüngliche Maske unverändert.
Die Eingabe muss eine nichtleere binäre Nasenmaske (0/1 oder 0/255) sein,
keine Klassenkarte. Das Skript lädt keine Modelle und überschreibt nicht den
Eingabepfad. Die PNG-Vorschau zeigt die Maske, kein simuliertes FLUX-Ergebnis.

### Wenn die gewünschte Änderung ausbleibt

Die folgenden Ursachen sind Prüfansätze; welche beim bisherigen Ergebnis
zutrifft, lässt sich ohne konkrete Eingaben und Ergebnisvergleich nicht bestimmen.

| Möglicher Grund | Beispiel / Prüfung | Lösungsansatz |
| --- | --- | --- |
| Maske zu eng | Die alten Nasenflügel bleiben schwarz und damit unveränderbar. | Die vollständige Nasenmaske erweitern, statt sie zu verkleinern. |
| Falsche Maske oder Klassenwahl | Die Vorschau markiert Haare oder das ganze Gesicht statt der Nase. | Eine neue binäre Maske mit `nose_binary_mask` erzeugen; für diese keine `--class-ids` angeben. |
| Veralteter Colab-Upload | Lokal wurde die Maske geändert, im Notebook wird noch die alte ZIP-Datei verwendet. | Transferpaket mit der neuen Maske erstellen und erneut hochladen; Maskenvorschau im Notebook prüfen. |
| Prompt zu allgemein oder widersprüchlich | „Beautiful face“ beschreibt keine Nasenform; „wider nose“ widerspricht „narrow nose“. | Gewünschte Form konkret beschreiben, etwa „narrow nose, smaller rounded nasal tip, subtly upturned tip“. |
| Nasenbereich im Bild sehr klein | Die Spitze umfasst nur wenige Pixel. | Ein ausreichend aufgelöstes Ausgangsbild verwenden und die Segmentierung dafür neu erzeugen; Maske und Bild müssen zusammenpassen. |
| Zu großer Bearbeitungsbereich | Lippen oder Augen verändern sich mit. | Ränder reduzieren und den Bereich erneut am Original kontrollieren. |
| Modell setzt die Form nur schwach um | Trotz passender Maske entsteht lediglich eine andere Hauttextur. | Zuerst mit gleichem Seed konkrete Promptvarianten vergleichen, danach mehrere Seeds ausprobieren. Die gewünschte Geometrie ist durch einen Prompt nicht garantiert. |

Für Colab die erweiterte Maske explizit einpacken:

```sh
uv run python -m src.inpainting.prepare_colab_bundle --image data/segmentation_test/05204.png --mask data/segmentation_masks/05204_nose_edit.pt
```

Im Notebook die Klassenwahl für die binäre Maske auf `None` setzen und die
Maskenvorschau prüfen. Bei Vergleichen jeweils nur einen Faktor ändern:
zunächst Originalmaske gegen erweiterte Maske bei gleichem Prompt, Seed und
Inferenzparametern; anschließend Prompts bei gleicher Maske. Die erweiterte Maske
schafft den benötigten Spielraum, garantiert aber noch keine bestimmte Nasenform.
Die Maskenverarbeitung lässt sich lokal ohne Gewichte testen; die visuelle
Qualität muss mit einem echten FLUX-Lauf geprüft werden.

### Beobachtung am Button-Nose-Versuch und nächste Tests

Beim visuellen Vergleich von `data/segmentation_test/05204.png` mit
`data/inpainting_results/20261107T142531_097541_after.png` sind Änderungen an
Nasenspitze und Nasenlochkonturen erkennbar. Eine deutlich schmalere Nase mit
angehobener Spitze ist jedoch nicht überzeugend umgesetzt: Die Spitze wirkt
weiter relativ breit; außerdem fallen unnatürliche Farb- und Texturübergänge auf.
Das ist eine visuelle Einschätzung, keine quantitative Bewertung der Nasenform.
Aus dem Bild allein lässt sich die Ursache nicht sicher bestimmen.

**Weitere Beobachtung beim Vergleich der bisherigen Ergebnisse:** Nach Einschätzung
des Nutzers wirkten die Nasenflügel bei den früheren Versuchen mit der kleineren,
unveränderten binären Nasenmaske schmaler, obwohl die Prompts damals eine breitere
Nase beschrieben. Mit der inzwischen erweiterten Bearbeitungsmaske und Prompts
für eine schmalere Nase wirken die Nasenflügel dagegen breiter. Das gewünschte
Verhältnis zwischen Prompt und Ergebnis erscheint damit in diesen Versuchen
umgekehrt. Dieser Befund ist bislang ein subjektiver Vergleich mehrerer Läufe;
ein kontrollierter Vergleich mit dokumentierten identischen Parametern steht aus.

Eine größere Maske gibt dem Modell mehr Freiheit, legt aber keine schmalere
Zielform fest. Sie kann auch zu einer breiteren oder anders rekonstruierten Nase
führen. Eine engere Maske fixiert mehr umgebende Bildinformation und kann dadurch
ein zurückhaltenderes Ergebnis begünstigen. Auch innerhalb der ursprünglichen
binären Maske können Nasenflügel schmaler erscheinen, etwa durch neu erzeugte
Haut, andere Schatten oder veränderte Nasenlochkonturen. Das widerspricht dem
Maskenprinzip nicht: Nur außerhalb der Maske bleiben die Pixel unverändert.
Die Erweiterung schafft also Spielraum für eine Konturänderung, ist aber keine
Garantie für eine Verbesserung und sollte möglichst gezielt dosiert werden.

Da sich in den bisherigen Versuchen sowohl Maske als auch Prompt geändert haben,
lässt sich der Unterschied nicht eindeutig einem der beiden Faktoren zuordnen.
Ein sinnvoller Gegenversuch ist eine Kombination aus zwei Masken und zwei Prompts:

| Bearbeitungsmaske | Prompt für breite Nase | Prompt für schmale Stupsnase |
| --- | --- | --- |
| Ursprüngliche binäre Nasenmaske | Referenzlauf A | Vergleichslauf B |
| Erweiterte Nasenmaske | Vergleichslauf C | Vergleichslauf D |

Für alle vier Läufe dasselbe Originalbild, denselben Seed, dieselbe Auflösung,
Schrittzahl und Guidance verwenden und die Einstellungen mit den Ergebnissen
aufbewahren. A gegen B und C gegen D zeigen die Promptwirkung bei gleicher Maske;
A gegen C und B gegen D zeigen die Maskenwirkung bei gleichem Prompt. Falls die
enge Maske besser funktioniert, diese als Ausgangspunkt behalten und nur so weit
erweitern, wie es die gewünschte Konturänderung erfordert. Für belastbarere
Aussagen den Vergleich anschließend mit weiteren, jeweils gleichen Seeds
wiederholen.

Das Notebook war bei der Prüfung auf `MAX_SIDE = 512`, `STEPS = 20` und
`GUIDANCE = 30.0` eingestellt. Das Originalbild hat 1024 × 1024 Pixel. Beim
Verkleinern auf 512 × 512 erhält auch die Nase weniger Pixel; das kann feine
Formänderungen erschweren. Die aktuellen Notebook-Einstellungen belegen nicht
rückwirkend die tatsächlich verwendeten Parameter einer importierten PNG-Datei;
dafür die zum jeweiligen Lauf exportierte Einstellungsdatei prüfen.

Für die nächsten Vergleiche jeweils nur einen Faktor ändern:

1. Bei gleichem Prompt, gleicher Maske, Auflösung und gleichem Seed
   `STEPS = 50` statt 20 testen. Mehr Schritte garantieren keine andere Geometrie.
2. Anschließend bei sonst gleichen Einstellungen einen anderen Seed testen.
3. Falls der GPU-Speicher reicht, `MAX_SIDE = 768` testen. Dazu die
   Masken-/Auflösungszelle erneut ausführen, damit Bild und Maske gemeinsam
   neu skaliert werden, danach die Generierungszelle ausführen.
4. Falls die Formänderung weiter zu schwach bleibt, als nächsten Ansatz einen
   vergrößerten Gesichtsausschnitt bearbeiten: So erhält die Nase bei gleicher
   Arbeitsauflösung mehr Pixel. Dieser Ausschnitt-Workflow ist im aktuellen
   Notebook noch nicht implementiert; er benötigt passend zugeschnittene Masken
   sowie das Rückübertragen des Ergebnisses an die ursprüngliche Bildposition.

### Welche Notebook-Zellen müssen erneut ausgeführt werden?

Solange derselbe Colab-Kernel läuft und Einrichtung, Bild sowie Maske noch im
Speicher vorhanden sind, muss für einen neuen Prompt nicht das ganze Notebook
erneut ausgeführt werden:

1. In **Phase A** `PROMPT` ändern und die vollständige Zelle ausführen. Sie
   berechnet und speichert die neue Textkodierung (Embeddings) und gibt die
   Textencoder danach frei. Eine bereits geladene Bildpipeline wird entfernt.
2. **Phase B** erneut ausführen, um das Bildmodell mit der neuen Textkodierung
   bereitzustellen. Die getrennten Ladephasen begrenzen den Speicherbedarf.
3. Die **Generierungszelle** und bei Bedarf anschließend den Export ausführen.

Nur den Prompttext zu ändern und direkt zu generieren reicht nicht: Die
Generierung verwendet die vorberechneten Embeddings. Das Notebook prüft auf
eine Abweichung zwischen `PROMPT` und `ENCODED_PROMPT` und fordert in diesem
Fall die Wiederholung von Phase A und B.

Bei unverändertem Prompt reicht für Änderungen an `SEED`, `STEPS` oder
`GUIDANCE` die Generierungszelle. Bei einer neuen Maske zuerst die aktualisierte
ZIP-Datei hochladen und entpacken sowie die Masken-/Auflösungszelle ausführen.
Phase A und B sind dafür nur nötig, wenn sich zusätzlich der Prompt geändert hat
oder die benötigten Modelle beziehungsweise Embeddings nicht mehr geladen sind.
Nach einem Kernel-Neustart oder einer neuen Colab-Sitzung die Einrichtung und
Ladephasen wieder von oben ausführen; ein bloßes Wiederverbinden mit einem noch
laufenden Kernel erfordert das nicht.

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
