# Manuelle Segment-Editoren

## Einfacher Start mit Auswahlfenster

```powershell
.venv/Scripts/python.exe -m src.warping
```

Im Fenster das Bild über **Durchsuchen** auswählen und den gewünschten Bereich
aus der Liste wählen. Bei Augen, Brauen und Ohren zusätzlich die Bildseite
auswählen. **Landmarken setzen und bearbeiten** startet die Punktmarkierung und
anschließend die Vorschau mit neutralen Reglern. Die Form wird vollständig im
Plot eingestellt; Zahlenwerte im Command sind dafür nicht erforderlich.
**Übernehmen** speichert Original, Ergebnis und JSON; die Pfade stehen im Terminal.
Schließen ohne Übernehmen bricht den Editor ab.

Beim Hintergrund werden stattdessen die gewählte Anzahl Schutzflächen markiert
und als Schutzrezept gespeichert. Er besitzt keine Formregler.
Der Fensterstart ist ebenfalls explizit mit `--gui` möglich.

Alle Landmarken werden beim Testen von Hand gesetzt. Modelle und Gewichte werden
dafür nicht geladen. Die Auswahl führt Punkt für Punkt durch die benötigten
Landmarken; Reihenfolge und Parameter sind in der jeweiligen Ordner-Anleitung beschrieben.

## Welche FACER-Klasse liegt wo?

Die Zuordnung bezieht sich auf `farl/celebm/448`. Gepaarte Klassen verwenden
jeweils einen gemeinsamen Editor mit getrennten Regionen pro Bildseite.

| FACER-ID und Klasse | Ordner / Editorname | Bearbeitung |
| --- | --- | --- |
| 0 `background` | [background](background/README.md) | Manuelle Schutzpolygone, keine eigene Verformung |
| 1 `neck` | [neck](neck/README.md) | Größe, Breite, Länge, obere/untere Breite, seitliche Wölbung, Lage |
| 2 `face` | [face](face/README.md) | Stirn, Schläfen, Wangen, Kiefer, Kinn, Asymmetrie und Lage |
| 3 `cloth` | [cloth](cloth/README.md) | Lokaler Kragenbereich: Öffnungsbreite, Tiefe, getrennte Seitenhebung |
| 4 `rr`, 5 `lr` | [ears](ears/README.md) | Bestehende Ohrregler plus oberer Ohrrand und Läppchenversatz |
| 6 `rb`, 7 `lb` | [eyebrows](eyebrows/README.md) | Größe, Länge/Dicke, Bogenhöhe/-position, Ansatz, Ende, lokale Dicke |
| 8 `re`, 9 `le` | [eyes](eyes/README.md) | Bestehende Augenregler plus gemeinsame Augengröße über `size` |
| 10 `nose` | [nose](nose/README.md) | Bestehende Nasenregler plus asymmetrische Flügel und seitlicher Spitzenversatz |
| 11 `imouth` | [mouth](mouth/README.md) | Vorhandenen Mundspalt und angrenzende Lippen gemeinsam verformen |
| 12 `llip` | [lower_lip](lower_lip/README.md) | Unterlippendicke und lokale Fülle; andere Lippenkontrollpunkte bleiben fest |
| 13 `ulip` | [upper_lip](upper_lip/README.md) | Oberlippendicke, lokale Fülle, Amorbogen; andere Lippenkontrollpunkte bleiben fest |
| 14 `hair` | [hair](hair/README.md) | Zusammenhängende Haarkappe: Silhouette, Seitenvolumen, Haaransatz |
| 15 `eyeg`, 16 `hat`, 17 `earr`, 18 `neck_l` | Ausgelassen | Brille, Kopfbedeckung, Ohrschmuck und Halskette |

Der gemeinsame [Lippeneditor](lips/README.md) bleibt für koordinierte Änderungen
beider Lippen erhalten. Die separate Ober-/Unterlippe benötigt ebenfalls die
zwölf Mundlandmarken, um die Nachbarkontur als feste Kontrollgeometrie zu behalten.
Die Bildseiten heißen immer `image-left` und `image-right`; keine anatomischen
Seiten aus FACER-Labelnamen ableiten.

## Einheitlicher Start

Die folgenden direkten Aufrufe sind optional für reproduzierbare Vorgaben.
Alle Formparameter können weggelassen werden, wenn nur die Regler im Plot
verwendet werden sollen, beispielsweise `nose --image BILD --select --preview`.

```powershell
.venv/Scripts/python.exe -m src.warping --help
.venv/Scripts/python.exe -m src.warping face --help
.venv/Scripts/python.exe -m src.warping face --image data/segmentation_test/05333.png --select --jaw-width 1.08 --preview
.venv/Scripts/python.exe -m src.warping eyebrows --image data/segmentation_test/05333.png --select both --arch 0.03 --preview
.venv/Scripts/python.exe -m src.warping neck --image data/segmentation_test/05333.png --select --width 0.9 --preview
.venv/Scripts/python.exe -m src.warping hair --image data/segmentation_test/05333.png --select --top-height 1.08 --preview
.venv/Scripts/python.exe -m src.warping cloth --image data/segmentation_test/05333.png --select --collar-width 1.1 --preview
```

Die gewählten Bilder sind Beispielpfade. Für Hals, Kragen und Haaransatz ein Bild
wählen, auf dem die in der Anleitung verlangte Kontur vollständig sichtbar ist.

Die drei zuerst zu prüfenden Merkmale sowie die getrennten Mundsegmente:

```powershell
.venv/Scripts/python.exe -m src.warping nose --image data/segmentation_test/05333.png --select --width 0.9 --preview
.venv/Scripts/python.exe -m src.warping lips --image data/segmentation_test/05102.png --select --upper-thickness 1.15 --lower-thickness 1.1 --preview
.venv/Scripts/python.exe -m src.warping eyes --image data/segmentation_test/05333.png --select both --size 1.1 --preview
.venv/Scripts/python.exe -m src.warping upper_lip --image data/segmentation_test/05102.png --select --upper-thickness 1.15 --preview
.venv/Scripts/python.exe -m src.warping lower_lip --image data/segmentation_test/05102.png --select --lower-thickness 1.15 --preview
.venv/Scripts/python.exe -m src.warping mouth --image data/segmentation_test/05102.png --select --opening 1.1 --preview
```

Auch die bisherigen Befehle wie `python -m src.warping.nose.editor ...`
funktionieren. Jeder Parameter hat einen Zahlenwert. Faktoren sind bei 1 neutral,
Verschiebungen und Winkel bei 0. Exakte Bedeutungen stehen in den Ordner-Anleitungen.
`--help` zeigt die Regler; es gibt noch keine automatische Landmarkenerkennung
für diese neuen Editoren. Die bisherigen optionalen Augenimporte bleiben verfügbar.

## Schutz manuell markieren

Zum Beispiel bei Änderungen der Gesichtskontur Augen und Mund schützen:

```powershell
.venv/Scripts/python.exe -m src.warping face --image data/segmentation_test/05333.png --select --jaw-width 1.08 --protect 2 --preview
```

Zuerst die Gesichtskontur markieren, danach zwei Schutzpolygone. Jedes Polygon
umlaufend anklicken und mit Enter abschließen. Die Polygone schützen ihre gesamte
Innenfläche; beim Laden der `edit.json` sind sie wieder vorhanden. Alternativ
mit `background` eine `protection.json` erstellen und über `--protection` laden.
Diese Optionen gehören zum gemeinsamen Editor; Augen behalten ihren eigenen Schutz.
Die Vorschau zeigt Schutzpolygone gelb und unveränderte/gewünschte Konturen cyan/magenta.

## Speichern und wiederholen

**Übernehmen** speichert, Schließen bricht ab. Ohne `--preview` wird die vorgegebene
Änderung nach der manuellen Markierung direkt berechnet und gespeichert.
Jeder Lauf speichert standardmäßig:

- `original.png`: EXIF-korrigiertes RGB-Ausgangsbild in Originalauflösung.
- `result.png`: Ergebnis in derselben Auflösung.
- `comparison.png`: Original, Ergebnis und verstärkte Differenz.
- `edit.json`: Bildfingerabdruck, manuelle Landmarken, Schutzpolygone und Parameter.
- `run.json`: Angeforderte Parameter, tatsächliche Geometrie, Begrenzung und Quellcodebezug.

Die absoluten Pfade zu beiden Bildern und beiden JSON-Dateien erscheinen im
Terminal. Standardziel bleibt `data/warping/runs/<Branch-Kennung>/<Merkmal>/...`.
`--output` ändert das Basisverzeichnis; jeder Lauf erhält einen eigenen Ordner.
Die Originaldatei wird nicht überschrieben. Die gespeicherte `original.png`
eignet sich ebenfalls zum erneuten Laden desselben Rezepts, da die RGB-Pixel übereinstimmen.

```powershell
.venv/Scripts/python.exe -m src.warping face --image PFAD/original.png --edit PFAD/edit.json --jaw-width 0.95 --preview
```

Der Editor muss zum Rezept passen. `--per-region` ermöglicht getrennte Werte
für gepaarte Merkmale; bei Augen heißt diese Option weiterhin `--per-eye`.

## Was ist bereits geprüft?

Automatisierte Tests prüfen Neutralstellung, Zahlenvalidierung, sichtbare Wirkung
jedes neuen Reglers auf synthetischen Bildern, Änderungsrichtungen, getrennte
Lippenkontrollpunkte, Schutzflächen, die Vorschau-Callbacks sowie Speichern und
pixelgleiches Wiederholen der neuen Editoren. Die manuelle Punktabfrage wird für
CLI-Tests simuliert; die Vorschau-Widgets werden mit einem nichtinteraktiven Backend bedient.

Die Wirksamkeit auf echten Gesichtern und die Bedienung in einem sichtbaren Fenster
müssen beim manuellen Test bewertet werden. Sicherheitsbegrenzungen sind weiterhin
Rasterprüfungen, keine anatomische Garantie. Haarmodell und Kragenmodell setzen
die in den jeweiligen Anleitungen beschriebene zusammenhängende sichtbare Kontur voraus.
Scheitel, Pony, Haarstruktur, neue Mundinnenflächen und echte 3D-Eigenschaften
werden nicht erzeugt. Automatisierung der Landmarken bleibt ein späterer Schritt.

## Kombinierte Änderungen nach den ersten Bildtests

Die Verformung wurde anhand der gespeicherten Augen-/Brauenläufe untersucht.
Randfixpunkte liegen jetzt am äußeren Rand der gemeinsamen Einflussfläche;
sie dürfen eine zweite bewegte Region nicht mehr blockieren. Die Sicherheitsbegrenzung
sucht genauer und stellt einzeln mehr Bewegung wieder her, wenn die vollständige
gemeinsame Verformung damit sicher bleibt. Die Verzerrungsgrenzen bleiben erhalten.

Die Vorschau zeigt jetzt die angeforderte Zielkontur orange, falls sie nicht erreicht
wird, und die erreichte Kontur magenta. Zielmaße und erreichte Maße sowie die Stärke
pro Region stehen im Plot, im Terminal und in `run.json`. Der bisherige einzelne
Wert `motion_scale` ist die kleinste dieser regionalen Stärken.

Brauen verwenden eine getrennte Mittellinie und Dicke. Details, Bildbefunde und
verbleibende Grenzen stehen unter [Kombinierte Änderungen](KOMBINIERTE_AENDERUNGEN.md).
