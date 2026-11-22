# Kontur-Editor für Augen

> Neue L?ufe liegen lokal unter `data/warping/runs/<Branch-Kennung>/`.
> Standard: Ergebnis, Vergleich und zwei JSON-Dateien. Zus?tzliche Diagnosebilder
> gibt es mit `--diagnostics`. ?ltere Beispielpfade unten bezeichnen fr?here L?ufe.
> Details und Auswahl guter Ergebnisse: [gemeinsame Anleitung](../README.md#speichern-und-wiederverwenden).

Acht Lidpunkte pro Auge steuern gemeinsam Innenwinkel, Oberlid, Außenwinkel und
Unterlid. Beide Augen werden in einem gemeinsamen Koordinatenfeld bearbeitet.
Alle Einstellungen beziehen sich auf das Original; das Bild wird nur einmal
kubisch abgetastet. Keine neuen Abhängigkeiten oder Modell-Downloads nötig.

## Start: beide Augen markieren

```powershell
.venv/Scripts/python.exe -m src.warping.eyes.editor --image data/segmentation_test/05333.png --select both --preset upturned --preview
```

`image-left` und `image-right` meinen die **Bildseite**. Je Auge zehn Klicks:

1. Innerer Winkel (Nasenseite).
2. Äußerer Winkel (Schläfenseite).
3. Drei Punkte direkt auf dem Oberlid bei etwa 25%, 50%, 75%, von innen nach außen.
4. Drei Punkte direkt auf dem Unterlid bei 25%, 50%, 75%, ebenfalls von innen nach außen.
5. Iriszentrum und Irisrand; deren Abstand bestimmt den Radius.

Die Fenstertitel führen durch die Reihenfolge. Auf der Lidkontur markieren,
nicht auf Wimpern oder Haut. Fenster schließen bricht ab. Falls nötig vorher
in PowerShell `$env:MPLBACKEND = 'TkAgg'` setzen.

Die Vorschau zeigt drei Ansichten: **unverändertes Original ohne Landmarken**,
Kontrollgeometrie und **Ergebnis ohne Landmarken**. Breite, Öffnung, Neigung
und tatsächlich angewandte Stärke stehen am Ergebnis. Begrenzte Vorgaben sind
orange markiert; ungültige Einstellungen werden ausdrücklich nicht angewandt.

Regler ändern, mit **Übernehmen** speichern. Schließen ohne
Übernehmen verwirft die Vorschau. Unten Auge wechseln; „Beide gleich einstellen“
überträgt beim nächsten Reglerwechsel alle sichtbaren Parameter auf beide Seiten.
Deaktivieren für asymmetrische Änderungen. **Neutral** setzt die ausgewählten
Parameter zurück. Der Iris-Modus ist direkt in der Ansicht umschaltbar.

Die **Form-Vorschau startet standardmäßig mit „Frei (Form)“**, damit Regler nicht
durch einen starren Iris-Kern fast vollständig abgeschwächt werden. Ein explizites
`--iris-mode follow` oder `--iris-mode fixed` wird berücksichtigt; vorhandene
Größen-/Blickänderungen starten in `follow`. Beim Start der Vorschau kann sich
der Modus eines geladenen Rezepts deshalb ändern. Für exakte Wiederverwendung
den Modus ausdrücklich angeben oder ohne `--preview` auswerten.
Außerhalb der Vorschau bleibt der Standard der Parameter-API `follow`.
Im freien Modus können Iris und Pupille mitverformt werden.

Irisgröße/Blickregler schalten automatisch auf „Mitführen (Iris)“. Bei „Fixiert“
sind diese Regler deaktiviert. Schnelle Reglerbewegungen werden gebündelt:
Berechnung nach einer kurzen Pause oder beim Loslassen, statt für jeden
Zwischenwert. Die Rechenzeit der letzten Vorschau wird angezeigt.

## Vorhandene Punkte und Segmentierung importieren

Für das bereits getestete im Bild rechte Auge:

```powershell
.venv/Scripts/python.exe -m src.warping.eyes.editor --image data/segmentation_test/05333.png --from-legacy data/warping/results/20261116T095145_889393Z/05333/points.json --mask data/maskgan/results/20261115T152720_725411Z/05333/seed_42/original_mask.png --class-id 5 --eye-name image-right --preset upturned --preview
```

Dabei werden deine Iris- und Winkelmarkierungen übernommen. Die semantische
Klassenkarte liefert obere/untere Kontur und zusätzliche stationäre
Augenbrauenpunkte. **Keine MaskGAN-Generation** wird ausgeführt. Die Maske muss
zum Bild gehören; abweichende Auflösung wird per Nearest Neighbor angepasst,
falsche Bildzuordnung aber nicht automatisch erkannt. Vorschau prüfen und bei
unpassender Segmentierung neu markieren. Augenbrauenpunkte sind einzelne
Fixpunkte, keine vollständige Pixelsperre.

## Regler und CLI-Parameter

| Parameter | Bedeutung |
| --- | --- |
| `--tilt-deg 8` | Neigung um +8° ändern; die Schläfenseite steigt auf beiden Bildseiten. Pivot: Mitte der Augenwinkel. |
| `--width 1.15` | Kontur 15% breiter um die Augenmitte. |
| `--opening 1.2` | Beide Lider 20% weiter von der Winkelachse weg. |
| `--upper-lid 1.2` | Nur Oberlid weiter öffnen. |
| `--lower-lid 0.8` | Unterlid zur Winkelachse anheben. |
| `--upper-curve 0.02` | Oberlidbogen zusätzlich um maximal 2% der ursprünglichen Augenbreite anheben. |
| `--lower-curve 0.02` | Unterlidbogen zusätzlich anheben; negativ = absenken. |
| `--inner-lift 0.03` | Innenwinkel um 3% der ursprünglichen Breite anheben; Wirkung läuft zur anderen Seite aus. |
| `--outer-lift 0.04` | Entsprechende Änderung am Außenwinkel. |
| `--shift-x 5`, `--shift-y -5` | Ganzes Auge in Bildkoordinaten verschieben; Pixel der Originalauflösung. |
| `--spacing 5` | Jedes ausgewählte Auge 5 Pixel nach außen. Bei beiden wächst der Abstand um insgesamt 10 Pixel. |
| `--iris-scale 1.1` | Iris isotrop skalieren; benötigt `follow`. |
| `--gaze-x 3`, `--gaze-y -2` | Iris geometrisch versetzen; benötigt `follow`. Keine physikalische 3D-Blickänderung. |

Neigung ist eine **Änderung**, kein absoluter Zielwinkel. Öffnung und Einzel-
Lidfaktoren multiplizieren sich. Kurven- und Winkeländerungen wirken in der
lokalen, anschließend geneigten Augenachse. Positive Lift-Werte heben an,
positive Y-Pixel bewegen im Bild nach unten. Parameter können kombiniert werden.

Presets: `neutral`, `upturned`, `downturned`, `wider`, `narrower`, `more-open`,
`squint`, `upper-lid-lift`, `lower-lid-lift`, `rounder`. Ein Preset startet mit
seinen neutralen Ausgangswerten; zusätzliche CLI-Werte überschreiben diese.

## Drei Iris-Modi

- `--iris-mode follow` (Standard): Der sichtbare Iris-Kern folgt Position und
  Neigung starr, optional isotrop skaliert. Breite/Öffnung strecken den Kern nicht.
- `--iris-mode fixed`: Sichtbaren Kern an Originalkoordinaten fixieren. Eher für
  kleine Lidänderungen; große Augenbewegungen werden dadurch stärker begrenzt.
  Irisgröße und Blickverschiebung sind hier ausgeschlossen.
- `--iris-mode free`: Gesamte Textur folgt der Kontur. Meist größere sichtbare
  Änderungen möglich, dafür können Iris und Pupille mitverformt werden.

Der Kern ist der Kreisanteil, der innerhalb von Ausgangs- und Zielöffnung
ausreichend Abstand zur Lidkontur hat. Die Übergangszone an den Lidern bleibt
beweglich. Es gibt **keine Zusage unveränderter Pixel der gesamten Iris**.
Mitbewegte Kernpixel werden interpoliert. `run.json` nennt Kernpixelzahl und,
bei Fixierung an denselben Koordinaten, deren Pixelgleichheit.

## Varianten ohne erneutes Klicken

Jeder Lauf speichert `edit.json` mit Bildfingerabdruck, Landmarken und Parametern
unter `data/warping/eye_edits/<Zeitstempel>/<Bildname>`. Rezept stets mit dem
**Originalbild** laden:

```powershell
.venv/Scripts/python.exe -m src.warping.eyes.editor --image data/segmentation_test/05333.png --edit PFAD/ZUR/edit.json --tilt-deg 10 --preview
```

Die neue Neigung ersetzt die vorherige. Kein erneutes Warping auf einem bereits
interpolierten Ergebnis. Andere Parameter bleiben ohne neues Preset erhalten.
Mit `--eyes image-left`, `image-right` oder `both` die bearbeiteten Seiten wählen.
Alle gewählten Augen müssen annotiert sein. Ein annotiertes, nicht ausgewähltes
Auge bleibt als feste Region geschützt.

Neigungsserie aus demselben Original:

```powershell
.venv/Scripts/python.exe -m src.warping.eyes.editor --image data/segmentation_test/05333.png --edit PFAD/ZUR/edit.json --sweep-tilt 0 3 6 9 --iris-mode follow
```

Galerie verschiedener Änderungen mit bewusst frei verformbarer Iris:

```powershell
.venv/Scripts/python.exe -m src.warping.eyes.editor --image data/segmentation_test/05333.png --edit PFAD/ZUR/edit.json --compare-presets neutral upturned downturned wider narrower more-open squint --iris-mode free
```

Die Preset-Galerie übernimmt nur den gewählten Iris-Modus und startet jede
Variante aus neutralen Parametern plus Preset. Sie ignoriert andere kombinierte
Reglerwerte. Es entstehen Einzelergebnisse plus `preset_gallery.png` bzw.
`tilt_sweep.png`. Prozentangaben zeigen, ob die Vorgabe abgeschwächt wurde.

## Asymmetrie, eigene Konturen und Rezepte

`--per-eye datei.json` überschreibt Parameter pro Seite:

```json
{
  "image-left": {"tilt_deg": 8, "opening": 1.1},
  "image-right": {"tilt_deg": 5, "opening": 1.0}
}
```

`--targets datei.json` erlaubt freie Zielkonturen: Augenname -> acht [x,y]-Paare
in Originalbildpixeln. Reihenfolge: Innenwinkel, drei Oberlidpunkte von innen
nach außen, Außenwinkel, drei Unterlidpunkte **von außen nach innen**. Diese
Kontur ersetzt die parametrische Lidform; Irissteuerung bleibt parametrisch.
Nicht zusammen mit Live-Vorschau oder Vergleichsserien verwenden.
Beim Laden eines solchen Rezepts schaltet ein neues Preset oder ein expliziter
Formparameter wieder auf parametrische Konturen um. Eine erneut übergebene
`--targets`-Datei hat Vorrang.

Die Annotation im Rezept enthält `contour`, `iris_center`, `iris_radius`, optional
`fixed_points` und `support_scale` (0.75–1.8). Größere Reichweite verteilt die
Verformung weiter, kann aber mehr Umgebung erfassen. Zusätzliche feste Punkte
helfen, sind keine vollständige semantische Pixelsperre.

## Begrenzungen und Ausgaben

Zu starke Stauchung, Dehnung, ungültige Konturen oder Abtastung außerhalb des
Bildes begrenzen die Stärke. Sie wird pro Auge verfeinert, wobei stets das gesamte
gemeinsame Feld geprüft wird. Unter 10% in einem Auge wird abgebrochen.
`--strict` lehnt jede erforderliche Abschwächung ab. Beide Augen werden gemeinsam
begrenzt. `effective_geometry` enthält die tatsächlich verwendeten Konturen;
`measured_tilt_change_deg` nennt die daraus gemessene Winkeländerung.

Rasterprüfungen beweisen weder globale Invertierbarkeit noch anatomische
Plausibilität. Außerhalb der Bearbeitungsmaske bleiben Originalpixel identisch.
Warping erzeugt keine neuen Details: vollständiges Blinzeln, starkes Öffnen mit
neuer Sklera, echte 3D-Blickänderung, neue Lidfalten, Farbe, Wimpern oder
Beleuchtung benötigen gegebenenfalls eine generative Ergänzung.

Das Verformungsfeld besitzt nun einen flachen Innenbereich um das Auge und
einen weiter außen liegenden weichen Übergang. So werden Lidkonturen nicht
bereits im Inneren abgeschwächt und anschließend durch übergroße RBF-Koeffizienten
verzerrt. Die Sicherheitsgrenzen bleiben erhalten. Bei erforderlicher Begrenzung
werden gemessene Verzerrungen verwendet, um unnötige Zwischenversuche zu überspringen.

Ausgaben: `original.png`, `result.png`, `comparison.png`, vergrößertes
`eye_comparison.png`, `edit_mask.png`, `difference_x4.png`, `edit.json`, `run.json`.
`geometry.png` zeigt Ausgangskontur in Cyan, tatsächliche Zielkontur in Magenta,
Verschiebungen in Rot und Irisradius/Fixpunkte in Gelb.

## API für eine spätere Sprachsteuerung

```python
from src.warping import EyeParameters, warp_eyes

# image: Original als PIL-Bild, eyes: Annotation aus edit.json
result, mask, metrics = warp_eyes(image, eyes, {
    'image-left': EyeParameters(tilt_deg=8, width=1.05),
    'image-right': EyeParameters(tilt_deg=8, width=1.05),
})
```

Freie Sprache wird noch nicht interpretiert. Die serialisierbare Schnittstelle
ist dafür vorbereitet. Die Landmarken werden einmal pro Bild bestimmt; alle
weiteren Varianten lassen sich ohne Interaktion berechnen.

```powershell
.venv/Scripts/python.exe -m unittest discover -s tests -p test_eye_editor.py -v
.venv/Scripts/python.exe -m unittest discover -s tests -p test_warping.py -v
.venv/Scripts/python.exe -m unittest discover -s tests -p test_eye_preview.py -v
```

## Gemeinsame Augengröße

`--size 1.1` vergrößert die gesamte Lidkontur um den Mittelpunkt zwischen den
Augenwinkeln: Breite und Öffnung werden gemeinsam skaliert. Neutral 1,
Bereich 0.8–1.25. Der Regler ist auch in der Vorschau vorhanden.
`width` und `opening` bleiben zusätzlich getrennt steuerbar und multiplizieren
sich mit `size`. Irisgröße bleibt ein eigener Regler (`iris_scale`);
bei `follow` wird die Irisposition entsprechend mitgeführt, bei `fixed` geschützt.
Der freie Vorschaumodus kann auch die Iristextur verformen.
Originalbild und absolute Bild-/JSON-Pfade werden nun immer gespeichert/ausgegeben.

Nach den ersten Bildtests zeigt die Vorschau zusätzlich die angeforderte Kontur
orange und die erreichte Kontur magenta. Ziel-/Ergebnismaße und die Stärke je Auge
machen eine Begrenzung sichtbar. `motion_scale` in `run.json` fasst nur die kleinste
regionale Stärke zusammen; die einzelnen Werte stehen unter `region_motion_scales`.
Die Iris-/Blickvorgaben bleiben verbindlich und können große Lidänderungen weiter
begrenzen. Die freie Formvariante darf Iris und Pupille verformen und ist kein
gleichwertiger Ersatz für eine natürliche Lidänderung mit runder Iris.
Bildbefunde: [Kombinierte Änderungen](../KOMBINIERTE_AENDERUNGEN.md).
