# DragGAN: nachvollziehbare Gesichtsversuche in getrennten Phasen

DragGAN benötigt für eigene Fotos zuerst eine Rekonstruktion im GAN-Raum. Die
offizielle Oberfläche bearbeitet GAN-Bilder und verweist für reale Bilder auf
Inversion, etwa PTI. Unser Ablauf verwendet den offiziellen DragGAN-Renderer
mit einer **eigenen, einfachen W+-Inversion mit LPIPS+MSE und festem Rauschen**.
Diese Inversion ist eine dokumentierte Vergleichsbasis, keine PTI-Reproduktion.
Wenn sie das Gesicht schlecht rekonstruiert, das als Grenze dieser Konfiguration
bewerten und später gegebenenfalls PTI ergänzen.

## Stand

- Offizieller Quellcode lokal bezogen und auf Schnittstellen geprüft.
- GPU-Pakete, Modell-Downloads, echte Inversion und Drag-Ergebnisqualität sind
  **noch nicht auf einer GPU validiert**. Der erste Colab-Probelauf ist erforderlich.
- Lokale Tests benötigen keine Gewichte oder GPU. Ein kleiner differenzierbarer
  CPU-Generator prüft echte Adam-Checkpoint-Wiederaufnahme gegen einen
  ununterbrochenen Lauf. Weitere Tests prüfen Rezepte, ZIPs, Fortschritt und Exporte.
- Der laufende DragDiffusion-Versuch wird nicht verändert. Für DragGAN eine
  separate Colab-Runtime und Python-Umgebung verwenden.

## 1. Lokal ein Eingangspaket vorbereiten

Alle Befehle im Projektstamm ausführen:

```powershell
.venv/Scripts/python.exe -m src.draggan.prepare --image data/segmentation_test/05102.png --pairs 1
```

Das Bild muss quadratisch sein. Es wird auf 512 × 512 Pixel skaliert, passend zum
gewählten FFHQ-Modell. Nichtquadratische Bilder zuvor bewusst zuschneiden; es
gibt kein stilles Zuschneiden oder automatische Gesichtsausrichtung. Frontal
ausgerichtete Gesichter eignen sich als erster Versuch. Für den Methodenvergleich
genau dasselbe Arbeitsbild und dieselbe Auflösung verwenden.

Auswahl: Polygon um den gesamten Bearbeitungsbereich mit mindestens drei Klicks
zeichnen, Enter drücken, dann Start und Ziel setzen. Beide Punkte müssen mit
etwas Abstand zum Rand im weißen Bereich liegen. Für symmetrische Änderungen
`--pairs 2` verwenden. Fenster schließen bricht ohne Paketablage ab.

Alternativ binäre Maske und Punktliste in Originalpixeln importieren:

```powershell
.venv/Scripts/python.exe -m src.draggan.prepare --image data/segmentation_test/05102.png --points PFAD/points.json --mask PFAD/mask.png --config src/draggan/config.example.json
```

Die Punktliste ist `[Start, Ziel, Start, Ziel, ...]`, jeder Punkt `[x, y]`.
Maske und Punkte beziehen sich auf das EXIF-ausgerichtete Originalbild und werden
gemeinsam skaliert. Weiß = bearbeitbar, Schwarz = geschützt. Der Adapter kehrt
die Maske für den Renderer intern korrekt um; dessen Maske meint Schutzbereiche.

Der Vorbereitungsbefehl gibt den konkreten Pfad der `edit.json` aus:

```powershell
$editPath = "DEIN_AUSGEGEBENER_PFAD/edit.json"
.venv/Scripts/python.exe -m src.draggan.run_experiment validate --edit "$editPath"
.venv/Scripts/python.exe -m src.draggan.prepare_colab_bundle --edit "$editPath"
```

Kein Modell wird dabei geladen. Die ZIP enthält Eingaben und Runner, keine
Gewichte oder früheren Ergebnisse. Einige reine CPU-Hilfsfunktionen für Bilder,
JSON und Branch-Kennungen werden mit DragDiffusion geteilt; der Diffusionsbackend
wird weder importiert noch in dieses ZIP aufgenommen.

## 2. Colab: jede Phase einzeln starten

[draggan_colab.ipynb](draggan_colab.ipynb) in einer **neuen GPU-Runtime** öffnen
und das neue DragGAN-ZIP hochladen. Zellen einzeln ausführen:

| Phase | Anzeige / gespeichertes Ergebnis |
| --- | --- |
| Umgebung installieren | Live-Paketausgabe; eigenes Python 3.10, PyTorch 2.5.1. |
| Quellcode laden | Git-Ausgabe und festgesetzter Commit. |
| Import-/GPU-Check | GPU, Speicher und Versionen; noch keine Modellinferenz. |
| Modelle laden | Byte-Fortschritt je Datei; Download getrennt von jeder Berechnung. |
| Eingabe prüfen | Bild-/Maskenfingerabdruck, Punkte und Parameter. |
| Pilot-Inversion | Nur 10 Schritte; sichtbare Schrittzahl, Prozent, Verlust und ETA. |
| Inversion fortsetzen | Gespeicherter Optimierer wird bis zum Gesamtbudget fortgesetzt. |
| Rekonstruktion ansehen | Original → Rekonstruktion → Differenz ×4. |
| Drag ausführen | Maximal 100 Schritte; zusätzlich Tracker-Zielabstand in Pixeln. |
| Export | Bilder, Rezepte, Metadaten, Inversionscheckpoint und Paketliste. |

Die Prozentanzeige bezieht sich auf das **Schrittbudget**, nicht auf die Qualität
oder den Anteil der gewünschten Formänderung. ETA wird aus den gemessenen
Schritten geschätzt; die ersten Schritte können unrepräsentativ sein. Modellladen
oder CUDA-Kompilierung haben keine verlässliche Gesamtschrittzahl: dort zeigt der
Runner eine laufende Zeitanzeige und die Backend-Ausgabe, keine erfundenen Prozente.
Download-Prozente gibt es nur bei bekannter Content-Length.

Standard ist `ops: "ref"`: Die offiziellen Referenzoperatoren verwenden normale
PyTorch-Operationen auf GPU und benötigen kein zusätzliches `nvcc`-Build. Das
kann langsamer als kompilierte Operatoren sein. Erst den Pilot messen. Mit
`ops: "cuda"` können spätere getrennte Versuche die CUDA-Erweiterungen verwenden;
dann müssen Compiler und Toolkit zu PyTorch passen. Operator-Modus in der
Auswertung festhalten und bei Änderung eine neue Inversion anlegen.

## 3. Was wird berechnet?

**Inversion:** Der Generator bleibt eingefroren. Optimiert wird ein W+-Latentcode,
damit das generierte Bild dem Arbeitsfoto ähnelt. Die Zielfunktion kombiniert
Pixel-MSE und einen VGG-basierten LPIPS-Merkmalsabstand. Rauschpuffer bleiben fest.
Standard: 200 Schritte, Lernrate 0.05. Das ist ein Startbudget, kein Versprechen
für eine gute Rekonstruktion. Die VGG-Datei und das FFHQ-Modell werden vorher
explizit geladen, nicht heimlich innerhalb des Optimierungsloops.

**Drag:** Derselbe vollständige Inversionscheckpoint wird geladen. Der offizielle
Renderer optimiert die frühen sechs W+-Schichten anhand der Featurepunkte.
Standard: maximal 100 Schritte, Lernrate 0.001. Vorzeitiger Stopp nach internem
Tracker-Kriterium ist möglich; die verbrauchten Schritte stehen in `run.json`.
`tracker_max_distance_px` misst Feature-Tracking, keine unabhängig erkannte
Gesichtslandmarke. Einen kleinen Tracker-Abstand immer visuell gegenprüfen.
Es gibt kein stilles Zurückkopieren der Originalpixel außerhalb der Maske.

## 4. Speicherung, Abbruch und Wiederaufnahme

```text
src/draggan/                         Code, Konfiguration, Notebook, Anleitung
external/DragGAN/                    ignorierter offizieller Checkout
data/draggan/
  inputs/<Branch-Kennung>/<Zeit>/    input.png, mask.png, edit.json
  models/                           FFHQ-/VGG-Gewichte plus Herkunft/Hash-JSONs
  inversions/<expliziter State>/     checkpoint.pt, inversion.json, preview.png
  runs/<Branch-Kennung>/<Zeit>/invert/ oder drag/
    result.png
    comparison.png
    edit.json
    run.json
  bundles/                          lokale Transfer-ZIPs
  imports/                          entpackte Colab-Downloads
  selected/                         bewusst ausgewählte Ergebnisse
```

Alle generierten Bereiche außer `selected/` sind Git-ignoriert. Die lokale
Standardablage trennt Branches. Colab verwendet die expliziten Ordner `colab`.
Der Branch der lokalen Vorbereitung bleibt im Rezept erhalten.

Pro **fertigem Lauf** gibt es genau zwei Bilder und zwei JSON-Dateien.
Die Inversionsdaten liegen separat: ein atomar ersetzter Checkpoint mit Latentcode
und Adam-Zustand, eine Metadatendatei und ein einzelnes aktualisiertes Vorschaubild.
Keine Bildserie pro Schritt. Vorhandene Ergebnisordner werden nicht überschrieben.
Eingangspaket und Zustandsordner für Wiederholungen aufbewahren.

Bei regulärer Pause mit `--stop-after 10` wird sofort ein Checkpoint geschrieben.
Im vollständigen Lauf wird standardmäßig alle 10 Schritte gesichert. Bei Abbruch
gehen höchstens die Schritte seit der letzten Sicherung verloren. Fortsetzen
mit demselben Eingangspaket und `--state`, ergänzt um `--resume`:

```bash
python -m src.draggan.run_experiment invert --edit input/edit.json --state data/draggan/inversions/colab/portrait --resume
```

Checkpoint und Metadaten werden gegen Bild, Modellhash, Upstream und
Inversionsparameter geprüft. Änderungen an Punkten oder Maske benötigen kein
neues Inversionstraining. Größeres Inversions-Schrittbudget ist mit demselben
Checkpoint möglich. Bei anderen Inversionsparametern neuen State-Ordner wählen.

**Die Drag-Optimierung selbst hat noch keine Wiederaufnahme mitten im Loop.**
Nach Abbruch startet sie aus der fertigen Inversion erneut; diese bleibt erhalten.
Der Notebook-Runner beendet bei Zellabbruch auch den zugehörigen Kindprozess.
Colab-Daten verschwinden beim Löschen der Runtime: Inversionscheckpoint über die
Download-Zelle sichern, bei Bedarf auch schon nach dem Pilot. Eine optionale
Wiederherstellungszelle ist im Notebook enthalten. Download enthält die Gewichte
des Basismodells nicht; diese werden in einer neuen Runtime erneut geladen.

Exporte tragen **AI Generated**, wie es der DragGAN-Upstream verlangt. Die
Differenzbilder und Pixelmesswerte werden **vor** dem Wasserzeichen berechnet,
damit die Beschriftung nicht als Modelländerung zählt. Original bleibt unverändert.
Es werden keine unmarkierten generierten Bilder als zusätzliche Dateien exportiert.

## 5. Vergleich auswerten

Zuerst Rekonstruktionsqualität ohne Drag beurteilen. Dann dieselben kleinen
Aufgaben wie bei DragDiffusion und Warping: Augenwinkel anheben, Nasenflügel
symmetrisch verschieben, Lippenkontur verändern. Original, Rekonstruktion und
bearbeitetes Bild gemeinsam betrachten. Für jede Methode dasselbe Arbeitsbild,
ähnlichen Zielumfang und dokumentierte Maske verwenden.

Getrennt erfassen: Vorbereitung, Download, Modellladen, Inversionszeit,
Drag-Zeit, Identität, Zielerreichung, Artefakte und Umgebungserhalt. Unsere
`elapsed_seconds` der Inversion zählen Optimierung/Checkpointing, nicht den
vorherigen Download oder das Modellladen. Das Notebook zeigt zusätzlich die
gesamte Aufrufdauer. Ein schneller Cache-Lauf ersetzt keine Erstlaufmessung.
Die vereinfachte Inversion nicht pauschal als Ergebnis von DragGAN+PTI ausweisen.

## Tests und Quellen

```powershell
.venv/Scripts/python.exe -m unittest discover -s tests -p test_draggan.py -v
```

- [DragGAN, offizieller Code](https://github.com/XingangPan/DragGAN), festgesetzt auf
  `336f120ce126aca6f55dc58537e76c10d19eabd0`.
- [Offizieller Renderer](https://github.com/XingangPan/DragGAN/blob/336f120ce126aca6f55dc58537e76c10d19eabd0/viz/renderer.py).
- [Modellquellen](https://github.com/XingangPan/DragGAN/blob/336f120ce126aca6f55dc58537e76c10d19eabd0/scripts/download_models.json).
- [NVIDIA-Projektor](https://github.com/NVlabs/stylegan2-ada-pytorch/blob/main/projector.py)
  als Referenz für den Vergleich mit aufwendigeren Inversionsverfahren.

Nur die offiziellen gewählten Checkpoints verwenden: Pickle-/TorchScript-
Dateien sind ausführbare Modellformate. Download-Manifeste halten Herkunft und
SHA256 fest; der selbst ermittelte Hash erkennt nachträgliche Änderungen, ist
aber kein unabhängig vom Anbieter signierter Echtheitsnachweis.
Der separat bezogene Upstream behält seine CC-BY-NC-/NVIDIA-Lizenzhinweise und
die Vorgabe zum Wasserzeichen. Drittanbieter-Checkout und Modellgewichte werden
nicht in der Versionsverwaltung erfasst.
