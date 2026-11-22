# Ohren: Größe, Form, Position und Läppchen

Zunächst ein gut sichtbares Ohr bearbeiten:

```powershell
.venv/Scripts/python.exe -m src.warping.ears.editor --image data/segmentation_test/05333.png --select image-right --preview
```

Für zwei sichtbare Ohren `--select both`; für die andere Bildseite
`--select image-left`. Verdeckte Ohren nicht anhand vermuteter Positionen markieren.
Links/rechts sind **Bildseiten**, unabhängig von anatomischen Bezeichnungen.

Acht Punkte je Ohr in dieser Reihenfolge:

1. Ohrspitze oben.
2. Oberer äußerer Ohrrand.
3. Äußerster seitlicher Ohrrand.
4. Unterer äußerer Ohrrand.
5. Tiefster Punkt des Ohrläppchens.
6. Innerer Läppchenansatz am Kopf.
7. Tragus / innerer Rand am Gehörgang.
8. Oberer Ohransatz am Kopf.

Diese Punkte laufen vom oberen Punkt über den äußeren Rand nach unten und
über den inneren Rand zurück nach oben. Gekreuzte Konturen werden abgelehnt.

| Regler / CLI | Wirkung |
| --- | --- |
| `--size 1.2` | Gesamtes Ohr größer. |
| `--width 1.2` | Ohrbreite ändern, relativ zur Ansatzseite. |
| `--height 0.85` | Ohr kürzer im Bild. |
| `--upper-width 1.2` | Oberen äußeren Ohrbereich verbreitern. |
| `--lobe-size 1.2` | Läppchen um seinen inneren Ansatz vergrößern. |
| `--lobe-length 1.2` | Läppchen nach unten verlängern. |
| `--protrusion 0.15` | Äußere Kontur um bis zu 15% der Ohrbreite seitlich nach außen. |
| `--spacing 5` | Jedes gewählte Ohr 5 Pixel nach außen versetzen; bei beiden +10 Pixel Gesamtabstand. |
| `--tilt-deg 8` | Bilddrehung im Uhrzeigersinn. |
| `--shift-x 5`, `--shift-y -5` | Verschiebung in Originalbildpixeln. |

`protrusion` und `spacing` werden anhand der Bildseite gespiegelt, sodass beide
Ohren nach außen gehen. Drehung und X/Y-Verschiebung beziehen sich dagegen
auf gemeinsame Bildkoordinaten. „Ausladung“ ist eine **2D-Annäherung**; kein
3D-Abstehen, keine neue Rückseite und keine Rekonstruktion verdeckter Flächen.
Haut, Haare, Hintergrund oder Schmuck im Einflussbereich können mitverformt werden.

Die Vorschau zoomt auf das unten ausgewählte Ohr. Bei zwei bearbeiteten Ohren
ist „Beide gleich einstellen“ anfangs aktiv. Ausschalten für Asymmetrien; dann
zwischen `image-left` und `image-right` wechseln. Ein annotiertes, nicht
ausgewähltes Ohr bleibt als feste Region geschützt.

Speicherung: `data/warping/ears_edits/<Zeitstempel>/<Bildname>/`.

```powershell
.venv/Scripts/python.exe -m src.warping.ears.editor --image data/segmentation_test/05333.png --edit PFAD/ZUR/edit.json --size 1.2 --preview
```

Mit einer beidseitigen Annotation nur rechts bearbeiten:

```powershell
.venv/Scripts/python.exe -m src.warping.ears.editor --image data/segmentation_test/05333.png --edit PFAD/ZUR/edit.json --regions image-right --width 1.2 --preview
```

Galerien werden pro Ohr gespeichert:

```powershell
.venv/Scripts/python.exe -m src.warping.ears.editor --image data/segmentation_test/05333.png --edit PFAD/ZUR/edit.json --compare-presets neutral smaller larger narrower wider protruding tucked small-lobes long-lobes
```

Details zu Rezepten, Begrenzungen und Nachbarregionen: [gemeinsame Anleitung](../README.md).

## Zusätzliche Konturregler

`upper_height` skaliert den vertikalen Abstand der beiden oberen Randpunkte zur
Ohrmitte (0.8–1.2, neutral 1). `lobe_shift` verschiebt die Läppchenpunkte seitlich
(−0.08 bis 0.08 der ursprünglichen Ohrbreite, neutral 0); positiv zeigt auf beiden
Bildseiten vom Kopf weg. CLI: `--upper-height 1.1 --lobe-shift 0.03`.
Keine zusätzlichen Klicks nötig. Keine Änderung der Topologie des Läppchenansatzes.
Originalbild und absolute Bild-/JSON-Pfade werden nun immer gespeichert/ausgegeben.
