# Warping-Editoren: Startbefehle und gemeinsame Bedienung

Alle Befehle im Projektordner ausführen. Vorhandene `.venv` verwenden; keine
neuen Pakete, Gewichte, Downloads oder GPU nötig. Die Editoren sind unabhängig
von MaskGAN und arbeiten auf der EXIF-korrigierten Originalauflösung.

## Ordnerstruktur

```text
src/warping/
  eyes/      editor.py, parameters.py, landmarks.py, shapes.py, deformation.py, preview.py
  nose/      editor.py, parameters.py, shapes.py, model.py
  lips/      editor.py, parameters.py, shapes.py, model.py
  ears/      editor.py, parameters.py, shapes.py, model.py
  common/    editor.py, preview.py, landmarks.py, deformation.py, model.py, numerics.py, geometry.py
```

Nase, Lippen und Ohren verwenden gemeinsame Bedienung, Rezeptverwaltung und
Mathematik. Ihre Landmarken, Parameter und Zielgeometrien sind getrennt definiert.
Die Aufgaben der gemeinsamen Dateien erklärt die [common-Anleitung](common/README.md).
Die Augen behalten ihren speziellen Irisschutz. Im Paketstamm bleiben nur diese
gemeinsame Anleitung und `__init__.py` als öffentlicher Bibliothekseinstieg.
Die alten Weiterleitungen wurden entfernt; Befehle verwenden jetzt ausschließlich
die unten aufgeführten Unterordner, zum Beispiel `src.warping.eyes.editor`.

## Starten

Augen, zehn Klicks je Auge:

```powershell
.venv/Scripts/python.exe -m src.warping.eyes.editor --image data/segmentation_test/05333.png --select both --preview
```

Nase, elf Klicks:

```powershell
.venv/Scripts/python.exe -m src.warping.nose.editor --image data/segmentation_test/05333.png --select --preview
```

Lippen, zwölf Klicks; Bild mit gut sichtbaren Lippen wählen:

```powershell
.venv/Scripts/python.exe -m src.warping.lips.editor --image data/segmentation_test/05102.png --select --preview
```

Ein sichtbares Ohr, acht Klicks:

```powershell
.venv/Scripts/python.exe -m src.warping.ears.editor --image data/segmentation_test/05333.png --select image-right --preview
```

Für beide sichtbaren Ohren `--select both`, für die andere Bildseite
`--select image-left`. Keine verdeckten Merkmale aus vermuteten Konturen markieren.
Die Fenstertitel erklären jeden Klick. Detaillierte Reihenfolgen und Regler:
[Augen](eyes/README.md), [Nase](nose/README.md), [Lippen](lips/README.md), [Ohren](ears/README.md).

Wenn Matplotlib kein interaktives Fenster öffnet:

```powershell
$env:MPLBACKEND = 'TkAgg'
```

## Vorschau

Immer drei Ansichten: unverändertes Original ohne Landmarken, Kontrollgeometrie,
Ergebnis ohne Landmarken. Die Regler werden nach kurzer Pause oder beim
Loslassen berechnet. **Übernehmen** speichert; Schließen bricht ab.
Es wird stets das Original verformt, nicht das vorherige interpolierte Ergebnis.

Die Anzeige nennt tatsächliche Breite/Höhe, angewandte Stärke und Rechenzeit.
Eine Begrenzung wird orange angezeigt. Ungültige Einstellungen werden ausdrücklich
nicht angewandt. **Einflussbereich** verteilt die Verformung auf mehr oder weniger
Umgebung; eine größere Reichweite kann Übergänge verbessern, aber mehr Nachbarn
erfassen. Bei Ohren wird auf die unten ausgewählte Seite gezoomt. Die Kopplung
beider Ohren lässt sich ausschalten. Größenfaktoren: 1 = neutral; Lifts: 0 = neutral.

## Speichern und wiederverwenden

Ausgaben nach Merkmal getrennt:

- `data/warping/eye_edits/`
- `data/warping/nose_edits/`
- `data/warping/lips_edits/`
- `data/warping/ears_edits/`

Jeder Lauf legt einen eigenen Zeitstempelordner an. `edit.json` enthält
bildgebundene Markierungen und Parameter. Die Datei mit dem **gleichen Original**
wieder laden, statt nochmals zu klicken. Beispiel Nase:

```powershell
.venv/Scripts/python.exe -m src.warping.nose.editor --image data/segmentation_test/05333.png --edit PFAD/ZUR/edit.json --width 0.85 --preview
```

`PFAD/ZUR/edit.json` durch den gespeicherten Pfad ersetzen. Einzelne Parameter
ersetzen ihre bisherigen Werte. `--preset` startet aus neutralen Parametern plus
Preset; zusätzliche CLI-Werte überschreiben es. Die Galerie `--compare-presets`
startet jede Variante separat aus neutralen Parametern und ignoriert sonstige
Reglerkombinationen. Bilder werden dabei stets aus demselben Original berechnet.

Dateien: `original.png`, `result.png`, `comparison.png`, `detail_comparison.png`,
`geometry.png`, `edit_mask.png`, `difference_x4.png`, `edit.json`, `run.json`.
Bei den Augen heißt der Detailvergleich `eye_comparison.png`. Ohren erhalten
zusätzlich `image-left_comparison.png` bzw. `image-right_comparison.png` und
bei Galerien je Seite eine eigene Galerie.

## Erweiterte Steuerung

Nase/Lippen/Ohren akzeptieren `--targets datei.json` mit expliziten Zielpunkten:
Regionsname -> [x,y]-Paare in derselben Reihenfolge wie bei der Markierung.
Nicht mit Vorschau oder Preset-Galerie kombinieren. Ein neues Preset oder ein
neuer Formparameter wechselt wieder auf parametrische Zielpunkte.

Mit `--per-region datei.json` lassen sich Ohren asymmetrisch einstellen:

```json
{
  "image-left": {"size": 0.9, "lobe_length": 1.1},
  "image-right": {"size": 1.1, "protrusion": 0.1}
}
```

Im Rezept können `fixed_points` (einzelne Bildkoordinaten) oder
`protected_polygons` (Liste geschlossener Nachbarregionen, jeweils mindestens
drei [x,y]-Paare ohne doppelte Schließkoordinate) ergänzt werden. Punkte fixieren
nur diese Stellen; Polygone schützen ihre gesamte Innenfläche. Überlappen sie
bewegte Landmarken, kann die Änderung abgelehnt oder stark begrenzt werden.
Augen verwenden weiterhin ihre spezielle Annotation und unterstützen nur ihre
dort dokumentierten Fixpunkte/Schutzmodi.

## Grenzen

Alle drei neuen Editoren prüfen Konturreihenfolge, Stauchung/Dehnung und
Bildgrenzen. Zu starke Vorgaben werden gemeinsam abgeschwächt; `motion_scale`
und `effective_geometry` zeigen die Umsetzung. `--strict` lehnt eine nötige
Abschwächung ab. Unter 10% wird abgebrochen, statt einen wirkungslosen Lauf zu
speichern. Außerhalb der Bearbeitungsmaske bleiben Originalpixel identisch.
Die Rasterprüfungen beweisen keine anatomische Plausibilität oder globale
Invertierbarkeit.

Innerhalb der Umgebung können Haut, Bart, Haare, Zähne, Schmuck oder Hintergrund
mitverformt werden. Ohne markierte Schutzpolygone gibt es keine automatische
semantische Sperre. Starke Drehung oder Größenänderung kann sichtbar verzerren.
Warping erzeugt keine neuen Zähne, Mundinnenflächen, Nasenlochdetails oder
verdeckten Ohrenrückseiten. Nasenlänge, Spitzenhebung und Ohrausladung sind
2D-Bildänderungen; echte 3D-Projektion/Blickwinkel benötigen andere Verfahren.

## Bibliothek und Tests

```python
from src.warping import NoseParameters, LipParameters, EarParameters
from src.warping import warp_nose, warp_lips, warp_ears

# region = eine Annotation aus edit.json, image = PIL-Original
result, mask, metrics = warp_nose(image, region, NoseParameters(width=0.85))
result, mask, metrics = warp_lips(image, lip_region, LipParameters(upper_thickness=1.3))
result, mask, metrics = warp_ears(image, ear_regions, {
    'image-left': EarParameters(size=0.9),
    'image-right': EarParameters(size=1.1),
})
```

Die serialisierbaren Parameter sind für eine spätere Sprachsteuerung vorbereitet;
freie Prompts werden noch nicht interpretiert. Markierungen sind einmalig manuell.
Die vorhandenen Augen können zusätzlich eine passende MaskGAN-Klassenkarte
importieren; für Nase/Lippen/Ohren gibt es hier noch keine automatische Erkennung.

```powershell
.venv/Scripts/python.exe -m unittest discover -s tests -p test_feature_warping.py -v
.venv/Scripts/python.exe -m unittest discover -s tests -p test_feature_editors.py -v
```
