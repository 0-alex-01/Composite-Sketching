# MaskGAN mit eigenen Bildern manuell testen

Alle Befehle im Projektordner `Composite-Sketching` ausführen. Die Modellläufe
startest du selbst. Repository und Checkpoint sind bereits vorhanden.

## Bild wählen und zwei Seeds vergleichen

```powershell
$bild = 'data/segmentation_test/05555.png'
.venv/Scripts/python.exe -m src.maskgan.run_experiment --image $bild --seeds 42 123
```

Für ein anderes Bild nur `$bild` ändern. Alternativ den Pfad direkt übergeben.
Ohne `--mask` wird das Bild auf 512×512 vorbereitet, mit Facer `farl/celebm/448`
segmentiert und per Dictionary in MaskGAN-Klassen übersetzt. Diese Maske wird
einmal pro Bild erzeugt und für alle Seeds wiederverwendet. Beim ersten Aufruf
können Facer-Gewichte heruntergeladen werden. Ohne erkanntes Gesicht bricht der
Lauf ab. Kein Training und kein vollständiger CelebAMask-HQ-Datensatz notwendig.

Standard ist **Rekonstruktion**: Zielmaske = Originalmaske.
Quadratische, ausgerichtete Porträts verwenden; der Ablauf führt kein automatisches
Face-Alignment durch. Neue Fotos können von der Bildverteilung des Trainings
abweichen. EXIF wird vor der Segmentierung berücksichtigt.

**Seeds:** Dieser `GlobalGenerator` hat keinen Rauscheingang und kein aktives
Dropout. Seine Zufallsinitialisierung wird vollständig vom Checkpoint ersetzt.
Bei gleichen Eingaben sind daher gleiche Ausgaben zu erwarten. Der Seed erzeugt
keine gezielten Stil- oder Nasenvarianten. Eventuelle GPU-Nichtdeterminismen wären
ebenfalls kein gesteuerter Stileffekt. Der Runner setzt Python-, NumPy- und
Torch-Seeds vor jeder Inferenz; ohne `--seeds` wird Seed 42 verwendet.

## Ein Auge unabhängig verändern

`--feature left-eye` wählt MaskGAN-Klasse 4, `--feature right-eye` Klasse 5.
Nur das ausgewählte Auge und seine Hautumgebung werden übernommen. Lokales
Compositing ist wie bei Lippen automatisch aktiv. Das andere Auge, Augenbrauen,
Nase, Lippen und alle anderen Nicht-Haut-Klassen bleiben laut Segmentierung
geschützt. Pro Lauf wird ein Merkmal gewählt; das unveränderte Auge dient als
Vergleich für Größen- oder Höhenunterschiede.

```powershell
$bild = 'data/segmentation_test/05102.png'

# Ein Auge kleiner (Breite und Höhe jeweils 80 %)
.venv/Scripts/python.exe -m src.maskgan.run_experiment --image $bild --feature left-eye --eye-width 0.8 --eye-height 0.8 --seeds 42 123

# Das andere Auge 4 Pixel nach oben verschieben
.venv/Scripts/python.exe -m src.maskgan.run_experiment --image $bild --feature right-eye --eye-shift-y -4 --seeds 42 123

# Größe und Verschiebung kombinieren
.venv/Scripts/python.exe -m src.maskgan.run_experiment --image $bild --feature left-eye --eye-width 0.9 --eye-height 0.8 --eye-shift-y 3

# Lokale Augen-Rekonstruktion ohne Änderung der Klassenkarte
.venv/Scripts/python.exe -m src.maskgan.run_experiment --image $bild --feature left-eye
```

Breiten-/Höhenfaktoren: 0.5–1.5, Standard 1.0. Verkleinert/vergrößert wird um die
Mitte des Rechtecks der ausgewählten Augenklasse. `--eye-shift-y` ist eine ganze
Pixelzahl bei **512×512**: negativ nach oben, positiv nach unten, Standard 0,
Bereich -32 bis 32. Die Augenbraue wird nicht mitverschoben.

Links/rechts sind die Bezeichnungen der Facer-/MaskGAN-Klassen, keine neu
berechnete Auswahl nach Bildschirmhälfte. Es wird nichts gespiegelt. Prüfe
`eye_selection.png`: Gelb markiert/beschriftet die ursprünglichen Augenklassen,
Cyan den Zielrahmen des gewählten Auges. Bei gedrehten Fotos oder abweichender
Links-/Rechtsvorstellung diese Vorschau zur Zuordnung verwenden.

Die alte Augenfläche wird in der Zielklassenkarte Haut. Die lokale Übernahme
umfasst **alte und neue Augenfläche**, damit beide Positionen bearbeitet werden
können. Eine reale Doppelkontur oder schlechte Augenrekonstruktion kann trotzdem
vom Generator stammen; eine exakte Umsetzung der gewünschten Form ist nicht
garantiert. Die Transformation verändert Klassenmasken, nicht direkt Bildpixel.

Kollisionen mit Augenbraue, anderem Auge, Brille oder sonstigen Nicht-Haut-Klassen
sowie Überschreiten des Bildrands führen zum Fehler mit Klassen-/Pixelangaben.
Dann Verschiebung/Größe reduzieren oder Segmentierung prüfen. Kleine Änderungen
werden auf ganze Maskenpixel gerundet. Fehlende Augenklassen werden nicht durch
die andere Seite ersetzt. Reine Verkleinerung ohne Verschiebung bleibt auf die
alte Augenfläche beschränkt und erhält Lücken in der Segmentierung.

`run.json` protokolliert Augenbreite, Augenhöhe und `eye_shift_y_px`. Metriken und
Bewertungsbogen unterscheiden beide Augen. Wie bisher gelten Pixelschutz und
Metriken gegenüber `original_512.png`; `result_raw.png` enthält die unbeschränkte
Generation. `--local-margin` und `--local-feather` gelten auch für Augen.
Für `--target-mask` die gewünschte Augenklasse über `--feature` wählen und
Größen-/Verschiebungsparameter weglassen. Nasen-, Lippen- und Augenparameter
werden nicht in einem Aufruf kombiniert.

## Oberlippe und Unterlippe getrennt ändern

MaskGAN unterscheidet `upper-lip` (Klasse 11), `lower-lip` (Klasse 12) und
Mundinnenraum (Klasse 10). Pro Lauf wird **ein** Merkmal gewählt.
Für Lippen ist lokales Compositing automatisch aktiv, auch ohne `--local`.
Die andere Lippe, Mundinnenraum/Zähne und alle anderen Nicht-Haut-Klassen
werden nach den Segmentierungsmasken ausgespart.

```powershell
$bild = 'data/segmentation_test/05102.png'

# Nur Oberlippe dicker
.venv/Scripts/python.exe -m src.maskgan.run_experiment --image $bild --feature upper-lip --lip-height 1.3 --seeds 42 123

# Nur Unterlippe dünner
.venv/Scripts/python.exe -m src.maskgan.run_experiment --image $bild --feature lower-lip --lip-height 0.8 --seeds 42 123

# Nur Oberlippe breiter
.venv/Scripts/python.exe -m src.maskgan.run_experiment --image $bild --feature upper-lip --lip-width 1.1

# Lokale Oberlippen-Rekonstruktion ohne Änderung der Klassenkarte
.venv/Scripts/python.exe -m src.maskgan.run_experiment --image $bild --feature upper-lip
```

`--lip-height` und `--lip-width` haben Standardwert 1.0 und Bereich 0.5–1.5.
Die Breite wird um die horizontale Mitte der Lippen-Klassenfläche skaliert.
Für die Dicke wird jede Bildspalte einzeln skaliert: Bei der Oberlippe bleibt
jeweils der untere Lippenrand fest, bei der Unterlippe der obere. Die Verformung
folgt damit der gekrümmten segmentierten Kontur und wächst vom Mund weg.
Beim reinen Dünnermachen (`--lip-width 1`, `--lip-height <= 1`) können ausschließlich
vorhandene Lippenpixel entfernt werden; Segmentierungslücken bleiben ausgespart.
Entfernte Lippenpixel werden Haut. Dies bleibt eine einfache 2D-Verformung.
Kollisionen mit Mundinnenraum, anderer Lippe oder anderen Klassen führen zum
Fehler; dann Faktoren reduzieren. Eine fehlende Lippenklasse führt ebenfalls
zum Fehler, statt automatisch beide Lippen auszuwählen.

Rand und Übergang lassen sich auch für Lippen mit `--local-margin` und
`--local-feather` einstellen. Nur Haut und die ausgewählte Lippe dürfen aus der
Generierung übernommen werden, auch wenn der Rand bis an die andere Lippe reicht.
Der Schutz setzt richtige Segmentierung voraus. Die Pixelgarantie gilt weiterhin
gegenüber dem vorbereiteten 512×512-Original. `result_raw.png` enthält dagegen
die vollständige Generation und kann beide Lippen verändert zeigen.

`run.json` protokolliert `feature`, `feature_class_id`, Breite und Dicke.
Die Metriken unterscheiden Oberlippe, Unterlippe und Mundinnenraum.
`local_comparison.png` zeigt Original, rohe und lokale Ausgabe.
`--target-mask` ist weiterhin möglich; auch dafür die gewünschte Lippe mit
`--feature` wählen. Größenfaktoren und `--target-mask` nicht kombinieren.
Nasen- und Lippenänderungen werden nicht im selben Aufruf kombiniert.
Ohne `--feature` bleibt die bisherige Nasenauswahl bestehen.

## Danach die Nasenbreite ändern

Für eine **lokale Änderung** `--local` ergänzen:

```powershell
$bild = 'data/segmentation_test/05555.png'
.venv/Scripts/python.exe -m src.maskgan.run_experiment --image $bild --nose-width 0.8 --local --seeds 42 123
```

Das Modell berechnet weiterhin ein vollständiges Bild. Für `result.png` wird
jedoch nur die Nase mit Umgebung übernommen. Außerhalb der Bearbeitungsmaske
bleiben die Pixel des **vorbereiteten 512×512-Originals** exakt erhalten.
Das ist keine Zusage unveränderter Pixel gegenüber der unskalierten Eingabedatei.

Die Bearbeitungsmaske umfasst die Vereinigung von alter und neuer Nasenklasse,
standardmäßig 6 Pixel zusätzlichen Rand und einen weichen Übergang mit
Blur-Radius 3 Pixel. Der Übergang ist endlich begrenzt; außerhalb wird Alpha
auf exakt null gesetzt. Klassen außer Haut/Nase werden in beiden Klassenkarten
ausgespart, auch wenn der Rand sie erreichen würde. Das schützt Augen und Mund
entsprechend der Segmentierung; falsch als Nase/Haut erkannte Bereiche können
weiterhin übernommen werden. Deshalb `edit_mask.png` visuell prüfen.

Rand und Übergang einstellen, z.B.:

```powershell
.venv/Scripts/python.exe -m src.maskgan.run_experiment --image $bild --nose-width 0.8 --local --local-margin 4 --local-feather 2
```

`--local-feather 0` erzeugt eine harte Kante. Größere Ränder übernehmen mehr
generierte Haut. Die Qualität der generierten Nase sowie passende Farbe und
Beleuchtung werden durch das Compositing nicht garantiert.

Zusätzliche Dateien: `result_raw.png` (vollständige Modell-Ausgabe),
`edit_mask.png` (Graustufen-Alpha) und `local_comparison.png`
(Original / vollständige Modell-Ausgabe / lokale Ausgabe).
`run.json` enthält `local_composite`, Rand, Übergang,
`outside_edit_mask_identical` und getrennte Metriken der lokalen und rohen Ausgabe.
Der Seedvergleich bezieht sich auf `result.png`, also bei `--local` die lokale Ausgabe.
Ohne `--local` bleibt `result.png` die vollständige Modell-Ausgabe.

```powershell
# Schmaler
.venv/Scripts/python.exe -m src.maskgan.run_experiment --image $bild --nose-width 0.8 --seeds 42 123
# Breiter
.venv/Scripts/python.exe -m src.maskgan.run_experiment --image $bild --nose-width 1.2 --seeds 42 123
```

`1.0` lässt die Zielmaske unverändert. Andere Werte skalieren die Nasenklasse
horizontal um ihr Zentrum. Entfernte Nasenpixel werden Haut; neue Nasenpixel
dürfen nur Haut/Nase ersetzen. Konflikte mit anderen Klassen und Bildrändern
führen zum Fehler. Zulässiger Bereich: 0.5–1.5. Die Änderung ist keine Garantie
für eine anatomisch korrekte neue Nase. Erst die Rekonstruktion selbst bewerten.

## Warum kann sich das ganze Gesicht ändern?

Eine **semantische Klassenmaske** beschreibt, welcher Bestandteil wo liegt:
Haut, Nase, Auge usw. Sie sperrt keine Pixel außerhalb einer Bearbeitungsregion.
MaskGAN erzeugt ein vollständiges 512×512-RGB-Bild aus Zielklassenkarte,
Originalklassenkarte und Stilinformationen des Originalbildes. Auch wenn du nur
die Nasenklasse änderst, können Haut, Augen, Mund und Hintergrund anders ausfallen.

Die binäre FLUX-Inpaintingmaske hat eine andere Funktion: Weiß erlaubt Bearbeitung;
außerhalb setzt der vorhandene FLUX-Code ausdrücklich Originalpixel wieder ein.
Mit `--local` verwendet der MaskGAN-Test nun ebenfalls einen solchen Kopierschritt.
Die semantische Zielmaske und die zusätzliche binäre/weiche Bearbeitungsmaske
erfüllen dabei unterschiedliche Aufgaben.

## Ergebnisse deiner Läufe

```text
data/maskgan/results/<Zeitstempel>/<Bildname>/
  seed_42/
    original_512.png       vorbereitetes Original
    result.png             vollständige MaskGAN-Ausgabe
    comparison.png         Original / Ausgabe / Differenz ×4
    original_mask.png      Klassen-PNG, IDs 0–18
    target_mask.png
    difference_x4.png
    run.json               Parameter, Hashes und Pixelmetriken
    review.md              Vorlage für deine Bewertung
  seed_123/                bei entsprechendem --seeds
  seed_comparison.png      bei mindestens zwei Seeds
  seed_comparison.json
```

`seed_comparison.json` prüft Pixelgleichheit der gespeicherten uint8-Ergebnisse;
`identical: true` bedeutet Gleichheit. Keine bitweise Prüfung der Float-Tensoren.
Haut, Identitätseindruck, Augen und Mund visuell prüfen. Pixelmetriken messen keine
biometrische Identität. Einen Edit gegen Original **und** Rekonstruktion vergleichen.
Jeder Aufruf erhält einen neuen Ordner; andere Ablage mit `--output data/meine_tests`.

## Vorhandene Klassenmasken verwenden (optional)

Ohne automatische Segmentierung eine vollständige Facer-Klassenkarte übersetzen,
keine binäre Nasenmaske:

```powershell
.venv/Scripts/python.exe -m src.maskgan.labels data/segmentation_masks/05204.pt data/maskgan/inputs/05204_maskgan_512.png --size 512
.venv/Scripts/python.exe -m src.maskgan.run_experiment --image data/segmentation_test/05204.png --mask data/maskgan/inputs/05204_maskgan_512.png --seeds 42 123
```

Die Maske muss wirklich zum gewählten Bild passen. Das Dictionary
`FACER_TO_MASKGAN` in `labels.py` übersetzt Namen, nicht zufällig gleiche IDs.
Facer-ID 10 bedeutet Nase, MaskGAN-ID 10 Mund. Bei anderen Parsern deren
`parser.label_names` als JSON-Liste mit `--label-names datei.json` angeben.
Unbekannte Klassen führen zum Fehler; die Umordnung korrigiert keine Erkennungsfehler.
Eine eigene MaskGAN-Zielklassenkarte kann über `--target-mask` übergeben werden,
alternativ zu `--nose-width`.

## Einrichtung und Code

`original/` enthält unveränderte Referenzdateien und die wiederverwendete
Architektur. `inference.py` enthält den angepassten Inferenzpfad; Herkunft,
Entscheidungen und Grenzen stehen in [EXPERIMENT.md](EXPERIMENT.md).
CPU ist Standard. `--device cuda` benötigt eine passende CUDA-PyTorch-Installation.
Torchvision muss zur Torch-Version passen; lokal ist eine CPU-Installation vorhanden.

Falls Repository und Gewichte in einer frischen Arbeitskopie fehlen:

```powershell
git clone https://github.com/switchablenorms/CelebAMask-HQ.git external/CelebAMask-HQ
git -C external/CelebAMask-HQ checkout 3f6c45df5e67130568f9459f24f8d6a5ff836d30
New-Item -ItemType Directory -Force data/maskgan/checkpoints
uv tool run --from gdown gdown 1AjhjO4tmIdTESQvFVX8Eaq06FkVEmxgo -O data/maskgan/checkpoints/maskgan_checkpoints.zip
.venv/Scripts/python.exe -m src.maskgan.prepare_checkpoint data/maskgan/checkpoints/maskgan_checkpoints.zip
```

Der offizielle Download ist ein ZIP, keine einzelne `.pth`-Datei.
Gewichte, eigene Eingaben und Ergebnisse sind gitignoriert. Der optionale
Beispielmodus `--samples 0` bleibt verfügbar.

Automatisierte Codeprüfungen (keine Modell- oder Bildqualitätstests):

```powershell
.venv/Scripts/python.exe -m unittest discover -s tests -p test_maskgan.py -v
```

Quellen: [Demo-Code](https://github.com/switchablenorms/CelebAMask-HQ/tree/master/MaskGAN_demo),
[Klassenreihenfolge](https://github.com/switchablenorms/CelebAMask-HQ/blob/master/face_parsing/Data_preprocessing/g_mask.py).
Ursprüngliche Lizenzhinweise bleiben in den Originaldateien erhalten.
