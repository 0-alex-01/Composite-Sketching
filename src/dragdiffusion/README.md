# DragDiffusion: vorbereitete Gesichtsversuche

Dieses Paket bereitet eigene Bilder vor und führt den **offiziellen Realbild-Ablauf**
von DragDiffusion über einen kleinen Adapter aus. Es implementiert keinen eigenen
Diffusionsalgorithmus. DragGAN hat einen eigenen Ablauf mit separater Inversion:
[DragGAN-Anleitung](../draggan/README.md).

## Stand und Voraussetzungen

- Lokal geprüft: Rezepte, Bild-/Maskenbindung, Koordinatenskalierung,
  Speicherung, Vergleichsplot, Transportpaket und Adapter mit simuliertem Backend.
- **Noch nicht geprüft:** Installation der separaten GPU-Umgebung, echtes
  LoRA-Training, Inversion und Ergebnisqualität auf CUDA. Ein bestandener lokaler
  Test ist kein Nachweis für erfolgreiche Modellinferenz.
- Offizieller Upstream: <https://github.com/Yujun-Shi/DragDiffusion>, festgesetzt auf
  `ebe659a9c5b722f25d9690e74d813fca96531f97`.
- Die Autoren empfehlen Linux/NVIDIA und nennen ca. 14 GB VRAM. Das ist eine
  Größenordnung, keine Zusage für jede GPU oder Bildgröße.
- Das Projekt verwendet eine aktuelle Python-/Diffusers-Umgebung für FLUX.
  DragDiffusion verwendet ältere Schnittstellen. Deshalb **separate Python-3.10-
  Umgebung**, keine Änderung an `pyproject.toml` oder der bestehenden `.venv`.
- `requirements-gpu.txt` ist ein festgesetzter Kompatibilitätsvorschlag, keine
  bereits auf GPU validierte Umgebung und kein vollständiger transitiver Lockfile.

## 1. Eingabebild, Maske und Punkte vorbereiten (lokal)

Im Projektstamm in PowerShell:

```powershell
.venv/Scripts/python.exe -m src.dragdiffusion.experiment --image data/segmentation_test/05102.png --prompt "A realistic frontal portrait of a person" --pairs 1
```

Das Fenster zeigt das Arbeitsbild. Zuerst einen Bearbeitungsbereich mit mindestens
drei Klicks als Polygon markieren und **Enter** drücken. Danach abwechselnd Start-
und Zielpunkt setzen. `--pairs 2` fragt zwei Paare ab. Schließen bricht ab; es wird
kein unvollständiger Versuch angelegt. Die Maske sollte die ganze gewünschte
Bewegung mit etwas Übergangsraum abdecken. Start und Ziel müssen darin liegen
und mindestens vier Pixel Abstand zum Bildrand haben.

Der Prompt beschreibt das **Originalbild**. Die Änderung bestimmen die Punktpaare.
Arbeitsbilder haben standardmäßig maximal 512 Pixel Seitenlänge. Abmessungen
werden auf Vielfache von 8 abgerundet; alle Methoden später mit demselben
Arbeitsbild vergleichen. Ergebnisse werden nicht künstlich auf die ursprüngliche
Bildauflösung hochskaliert. EXIF wird vor der Skalierung berücksichtigt.

Alternativ eine binäre PNG-Maske und Punkte in Pixelkoordinaten des
EXIF-ausgerichteten **Originalbildes** importieren:

```powershell
.venv/Scripts/python.exe -m src.dragdiffusion.experiment --image data/segmentation_test/05102.png --prompt "A realistic frontal portrait of a person" --points PFAD/points.json --mask PFAD/mask.png
```

`points.json` enthält zum Beispiel `[[100, 120], [100, 114]]`: Start und Ziel,
dann gegebenenfalls weitere Paare. Dies ist nur ein Formatbeispiel, keine passende
Annotation für das Beispielgesicht. Maske und Punkte werden gemeinsam skaliert.
Maske: Schwarz erhalten, Weiß bearbeitbar; 0/1 und 0/255 werden akzeptiert.

Parameter über `--config src/dragdiffusion/config.example.json` laden.
Diese Vorlage darf für konkrete Vergleiche kopiert und angepasst werden. Nicht
unterstützte Parameter werden abgelehnt. Vorbereitungen überschreiben keine
bestehenden Ordner. Der Befehl gibt den vollständigen Pfad zur `edit.json` aus.

Ohne GPU und ohne Downloads prüfen:

```powershell
.venv/Scripts/python.exe -m src.dragdiffusion.run_experiment --edit PFAD/edit.json --validate-only
```

## 2. Auf einer GPU ausführen

### Colab

Ein transportables Paket erzeugen:

```powershell
.venv/Scripts/python.exe -m src.dragdiffusion.prepare_colab_bundle --edit PFAD/edit.json
```

Dann [dragdiffusion_colab.ipynb](dragdiffusion_colab.ipynb) in Colab öffnen, eine
GPU-Runtime wählen und die Zellen von oben ausführen. ZIP hochladen. Das Notebook
installiert eine separate Python-3.10-Umgebung mit `uv`, holt den festgesetzten
Upstream, prüft dessen Imports und startet Kontrolllauf und Bearbeitung.
Die Installation lädt Pakete; der erste Modelllauf lädt zusätzlich Gewichte.
Das Notebook trennt zunächst einen Zwei-Schritte-LoRA-Test, das vollständige
LoRA-Training, die Kontrollrekonstruktion und die Punktbearbeitung in eigene
Zellen. `python -m src.dragdiffusion.train_lora --edit PFAD/edit.json --smoke-test`
testet nur zwei echte Trainingsschritte und verwirft die Testgewichte. Ohne
`--smoke-test` wird die im Rezept konfigurierte LoRA im regulären Cache gespeichert
und später von den Bildläufen wiederverwendet. Der Originalprompt und die
Originalkonfiguration im Eingangspaket werden durch den Probelauf nicht geändert.
Bei langer Stille gibt der Trainingsbefehl standardmäßig alle 120 Sekunden einen
Python-Stack-Dump aus. Dessen Überschrift `Timeout` ist eine Diagnosemeldung,
kein Abbruch und keine neue Fehlerursache. `--diagnostics-seconds 0` deaktiviert sie.
Das Notebook streamt Standardausgabe und Fehlermeldungen des Python-Prozesses.
Ein Timer zeigt auch während stiller Phasen die verstrichene Zeit (keine
Prozentprognose). Das LoRA-Training erhält einen eigenen `tqdm`-Balken für seine
Trainingsschritte; Modellladen und Diffusion werden durch Phasenmeldungen ergänzt.
Live-Ausgabe und Timer sind direkt im aktuellen Notebook enthalten; dafür kann
auch ein älteres Eingangspaket verwendet werden. Backend-Phasenmeldungen und
LoRA-Trainingsbalken benötigen den aktuellen Adapter im ZIP. Ein laufender
älterer Prozess erhält Änderungen nicht nachträglich.
Zum Schluss das Ergebnis-ZIP herunterladen. LoRAs werden nicht automatisch
mit heruntergeladen. Für eine Wiederholung nach Runtime-Ende diese bei Bedarf
separat aus `data/dragdiffusion/cache/` sichern.

### Eigene Linux-/WSL-GPU-Umgebung

Im Projektstamm (installiertes `uv` vorausgesetzt):

```bash
uv venv .venv-dragdiffusion --python 3.10 --no-project
uv pip install --python .venv-dragdiffusion/bin/python -r src/dragdiffusion/requirements-gpu.txt
.venv-dragdiffusion/bin/python -m src.dragdiffusion.setup_backend
.venv-dragdiffusion/bin/python -m src.dragdiffusion.check_environment
.venv-dragdiffusion/bin/python -m src.dragdiffusion.run_experiment --edit PFAD/edit.json --reconstruct
.venv-dragdiffusion/bin/python -m src.dragdiffusion.run_experiment --edit PFAD/edit.json
```

Die offizielle Oberfläche muss dafür nicht gestartet werden. Der Adapter ruft
die offiziellen Funktionen direkt auf. Der Checkout bleibt unverändert und wird
auf Commit-ID sowie Änderungen an erfassten Dateien geprüft.

Die Modell-ID in der Vorlage entspricht dem historischen Upstream-Standard.
Falls diese Quelle nicht erreichbar ist, eine verfügbare **kompatible SD-1.5-
Quelle** oder einen lokalen Modell-Snapshot unter `config.model` eintragen.
SDXL und FLUX sind hier keine austauschbaren Backends. Modellzugang und
gegebenenfalls dessen Nutzungsbedingungen müssen zur gewählten Quelle passen.
Für belastbare Wiederholungen einen unveränderlichen lokalen Snapshot verwenden
und dessen Revision/Dateihashes mit der Auswertung festhalten. Ein Modellname
allein garantiert keine identischen Gewichte zu späteren Zeitpunkten.

Bei Importfehlern zuerst `check_environment` ausführen und die getrennte Umgebung
prüfen. Bei `No module named 'pkg_resources'` fehlt die von älterem Lightning
benötigte Kompatibilitätsbibliothek. `requirements-gpu.txt` enthält deshalb
`setuptools==69.5.1`. Eine bereits laufende Colab-Umgebung reparieren mit:

```python
subprocess.run(['uv', 'pip', 'install', '--python', python_gpu, 'setuptools==69.5.1'], check=True)
run_module('check_environment')
```

`pkg_resources` wurde in Setuptools 82 entfernt; ein ungeprüftes Upgrade auf die
neueste Version hilft hier nicht. Siehe [Setuptools-Dokumentation](https://setuptools.pypa.io/en/stable/deprecated/pkg_resources.html).

Bei knappem Speicher ein neues Paket mit kleinerem `--max-side` vorbereiten
oder `lora_batch_size` reduzieren und dies als eigenen Versuch dokumentieren.
Kein stiller CPU-Fallback: der offizielle Realbild-Code benötigt CUDA.

## 3. Speicherung und Wiederholung

```text
src/dragdiffusion/             Quellcode, Notebook, Konfigurationsvorlage, Dokumentation
src/draggan/                   separate DragGAN-Versuche und Anleitung
external/DragDiffusion/        ignorierter offizieller Checkout
data/dragdiffusion/
  inputs/<Branch-Kennung>/<Zeit>/    input.png, mask.png, edit.json
  cache/<Trainingskennung>/         LoRA-Gewichte und training.json
  runs/<Branch-Kennung>/<Zeit>/edit/ oder reconstruction/
    result.png
    comparison.png
    edit.json
    run.json
  bundles/                    ignorierte Transfer-ZIPs
  imports/                    lokal entpackte Colab-Ergebnisse
  selected/                   bewusst ausgewählte, bei Bedarf versionierte Ergebnisse
```

Ein Lauf enthält **genau zwei Bilder und zwei JSON-Dateien**:

| Datei | Bedeutung |
| --- | --- |
| `result.png` | Unveränderte Ausgabe des generativen Backends in Arbeitsauflösung. |
| `comparison.png` | Original, Ergebnis und absolute Differenz ×4 nebeneinander. |
| `edit.json` | Kopie der Eingaberezeptur mit Prompt, Punkten, Parametern und Fingerabdrücken. |
| `run.json` | Branch/Commit, Laufart, Upstream-Version, Paketversionen, GPU, Laufzeit und einfache Bilddifferenzen. |

Die beiden Kontroll-/Bearbeitungsläufe sind getrennte Versuche mit je vier Dateien.
Keine Zwischenbilder, Trainingsschritt-Bilder oder zusätzlichen UI-Plots landen
im Ergebnisordner. Der vom Upstream zwangsläufig erzeugte UI-Plot wird in einem
temporären Ordner abgelegt und anschließend entfernt. Es gibt keine automatische
Löschung älterer Ergebnisse.

**Das Eingangspaket aufbewahren:** Die vier Ergebnisdateien allein sind kein
vollständiges Paket für eine Wiederholung. `input.png` und `mask.png` bleiben im
Eingabeordner. Zur erneuten Ausführung dessen `edit.json` verwenden. Eine
Ergebnis-`edit.json` kann zusammen mit den zugehörigen beiden Eingabedateien in
einen eigenen Paketordner kopiert werden. Dateinamen und Fingerabdrücke werden
geprüft. Das Colab-ZIP enthält das Eingangspaket bereits.

Der LoRA-Cache hängt von Bild, Prompt, Trainingsparametern und Upstream-Commit
ab. Verschiedene Punktziele können dieselbe LoRA verwenden. Bei einem Wechsel
der tatsächlichen Gewichte hinter derselben Modell-ID einen **neuen `--cache`
Ordner** verwenden; alternativ von Anfang an getrennte lokale Modell-Snapshots
eintragen. Ein vorhandener unvollständiger Cache wird nicht still überschrieben.

`--output` beim Vorbereiten setzt einen neuen Paketordner; beim Ausführen setzt
es den neuen Ergebnisordner direkt. Eigene Pfade außerhalb der ignorierten
Bereiche müssen selbst vor versehentlichem Committen geschützt werden.
Branch-Kennungen trennen lokale Läufe; in Colab ohne Git steht `no-git` im
Standardpfad. Der Herkunftsbranch der Vorbereitung bleibt im Rezept erhalten.

Gute Ergebnisse bewusst mit dem Eingangspaket und einer kurzen Bewertung nach
`data/dragdiffusion/selected/<Name>/` kopieren und gezielt committen. Ein `git add`
auf den ignorierten Laufordner nimmt Versuche nicht automatisch auf.

## 4. Versuchsplan für den Methodenvergleich

Zuerst 3–5 eigene Gesichter mit identischen Arbeitsbildern wählen. Keine fremden
Beispielpunkte ungeprüft übernehmen. Pro Gesicht zunächst eine kleine, dann eine
stärkere Änderung je Aufgabe testen:

| Aufgabe | Punktanweisung | Zu prüfen |
| --- | --- | --- |
| Augenwinkel | Äußeren Winkel leicht anheben | Iris, Lider, zweites Auge und Identität erhalten? |
| Nasenbreite | Nasenflügel symmetrisch nach innen ziehen | Zielbreite, Nasenlöcher, Hautübergänge plausibel? |
| Lippenform | Mundwinkel oder Lippenkontur gezielt verschieben | Zähne, Textur, Symmetrie und Umgebung erhalten? |

1. Kontrolllauf `--reconstruct`: gleiche LoRA und Inversion, aber Start = Ziel und
   null Optimierungsschritte. Zeigt Rekonstruktionsveränderungen des gesamten Ablaufs.
2. Bearbeitung mit den gewünschten Punkten. Maske, Auflösung und Prompt für
   beide Läufe identisch halten.
3. Mit Warping, MaskGAN und FLUX dieselbe gewünschte Formänderung vergleichen.
   Warping kann dieselben Punktziele erhalten; MaskGAN/FLUX haben andere
   Steuerschnittstellen. Diesen Unterschied in der Auswertung offen angeben.
4. Erst nach Einzeltests Kombinationen untersuchen; DragGAN separat auswerten.

Bewertung pro Fall: Ziel erreicht, Identität erhalten, Artefakte, Änderungen
außerhalb der Maske, Vorbereitungszeit, LoRA-Trainingszeit, Bearbeitungszeit und
VRAM. `run.json` enthält einfache Pixelunterschiede und GPU-Bezeichnung, **keinen**
automatischen Identitäts- oder Zielerreichungsnachweis und keine VRAM-Spitzenmessung.
Cache-Wiederverwendung wird ausgewiesen; warme Läufe nicht als gesamte
Erstbearbeitungszeit ausgeben.

Diffusion kann trotz Maske andere Bildbereiche ändern. Diese Änderungen werden
nicht nachträglich durch Originalpixel verdeckt. Eine Differenz zum Original
beweist keine erfolgreiche Formänderung. Kontrolllauf und Endergebnis auch
direkt miteinander betrachten. Die Kontrollrekonstruktion ist der vollständige
offizielle Ablauf ohne Punktoptimierung, keine separat implementierte reine
DDIM-Rekonstruktion.

Der Upstream verwendet Trainingsseed 0 und Bearbeitungsseed 42; diese sind
dokumentiert, nicht frei konfigurierbar. 50 DDIM-Schritte und Guidance 1.0 sind
ebenfalls Upstream-Vorgaben. Gleiche Seeds garantieren nicht auf jeder Hardware
bitidentische Ergebnisse.

## Tests

```powershell
.venv/Scripts/python.exe -m unittest discover -s tests -p test_dragdiffusion.py -v
```

Tests arbeiten ausschließlich in temporären Ordnern, ohne Download, GPU oder
Modellgewichte. Sie prüfen auch, dass ungültige Rezepte/Abbrüche keine
Versuchsordner hinterlassen und existierende Ergebnisse nicht überschrieben
werden. Sie ersetzen den GPU-Importcheck und die visuelle Bewertung nicht.

## Quellen

- [Offizieller Code und Installationshinweise](https://github.com/Yujun-Shi/DragDiffusion)
- [Realbild- und LoRA-Schnittstellen](https://github.com/Yujun-Shi/DragDiffusion/blob/ebe659a9c5b722f25d9690e74d813fca96531f97/utils/ui_utils.py)
- [Trainingsimplementierung](https://github.com/Yujun-Shi/DragDiffusion/blob/ebe659a9c5b722f25d9690e74d813fca96531f97/utils/lora_utils.py)
- [Paper, CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/papers/Shi_DragDiffusion_Harnessing_Diffusion_Models_for_Interactive_Point-based_Image_Editing_CVPR_2024_paper.pdf)

Der Upstream wird separat bezogen und behält seine Lizenzhinweise (Apache 2.0
für den DragDiffusion-Algorithmus). Modellgewichte können eigene Bedingungen haben.
