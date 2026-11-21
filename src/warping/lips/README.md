# Lippen: getrennte Dicke, Mundwinkel und Amorbogen

```powershell
.venv/Scripts/python.exe -m src.warping.lips.editor --image data/segmentation_test/05102.png --select --preview
```

Einmal zwölf Punkte direkt auf den sichtbaren Lippenkanten markieren.
Links/rechts meinen die Bildseiten; die Fenster führen durch diese Reihenfolge:

1. Linker Mundwinkel.
2. Äußere Oberlippenkante links zwischen Winkel und Amorbogen.
3. Linke Spitze des Amorbogens.
4. Mittlere Vertiefung des Amorbogens.
5. Rechte Spitze des Amorbogens.
6. Äußere Oberlippenkante rechts.
7. Rechter Mundwinkel.
8. Äußere Unterlippenkante rechts.
9. Äußere Unterlippenkante unten in der Mitte.
10. Äußere Unterlippenkante links.
11. Innere Oberlippenkante am Mundspalt in der Mitte.
12. Innere Unterlippenkante am Mundspalt in der Mitte.

Bei geschlossenem Mund liegen 11 und 12 auf derselben sichtbaren Linie; sie
dürfen dann identisch sein. Der Öffnungsregler meldet ausdrücklich, dass kein
vorhandener Spalt skaliert werden kann. Die Dicken- und Mundwinkelregler bleiben
nutzbar. Bei Bart, Haaren oder verdeckten Konturen ein geeigneteres Bild wählen,
statt unsichtbare Lippenkanten zu schätzen.

| Regler / CLI | Wirkung |
| --- | --- |
| `--width 1.15` | Gesamte Mundbreite vergrößern. |
| `--upper-thickness 1.3` | Äußere Oberlippe von ihrer inneren Kante weg verformen. |
| `--lower-thickness 1.3` | Unterlippe getrennt dicker machen. |
| `--opening 1.2` | Bereits sichtbaren Mundspalt größer skalieren. |
| `--cupid-lift 0.08` | Amorbogen um 8% der ursprünglichen Lippenhöhe anheben. |
| `--cupid-width 1.15` | Die beiden Spitzen des Amorbogens weiter auseinander. |
| `--corner-lift 0.04` | Beide Mundwinkel um 4% der ursprünglichen Mundbreite anheben. |
| `--left-lift 0.04` | Nur den bildlinken Mundwinkel anheben. |
| `--right-lift -0.04` | Nur den bildrechten Mundwinkel absenken. |
| `--tilt-deg 5` | Gesamten Mund im Bild im Uhrzeigersinn drehen. |
| `--shift-x 5`, `--shift-y -5` | Verschiebung in Originalbildpixeln. |

1 = unverändert bei Faktoren, 0 bei Verschiebungen/Lifts. Positive Lift-Werte
heben an; positive Y-Pixel bewegen nach unten. Dickenänderung ist geometrisch,
keine Simulation von echtem Lippenvolumen. Mundinnenraum und Zähne können in
der lokalen Umgebung mitverformt werden; es gibt keine automatische Zahnsperre
und keine Synthese neu sichtbar werdender Zähne oder Mundinnenflächen.

Speicherung: `data/warping/lips_edits/<Zeitstempel>/<Bildname>/`.

```powershell
.venv/Scripts/python.exe -m src.warping.lips.editor --image data/segmentation_test/05102.png --edit PFAD/ZUR/edit.json --upper-thickness 1.3 --preview
```

Vergleich aller typischen Änderungen:

```powershell
.venv/Scripts/python.exe -m src.warping.lips.editor --image data/segmentation_test/05102.png --edit PFAD/ZUR/edit.json --compare-presets neutral fuller thinner upper-fuller lower-fuller wider narrower smile frown cupid-bow
```

Ansicht, Speicherung und Begrenzungen: [gemeinsame Anleitung](../README.md).

## Zusätzliche lokale Fülle

`upper_center_fullness` und `lower_center_fullness` verändern die mittlere Dicke
gegenüber den Rändern unabhängig. `left_fullness` und `right_fullness` verändern
die Fülle der bildlinken/bildrechten Hälfte beider Lippen. Alle vier sind Faktoren
mit Neutralwert 1 und Bereich 0.8–1.2; CLI zum Beispiel `--upper-center-fullness 1.1`.
Die Wirkung läuft zur jeweils anderen Hälfte beziehungsweise zu den Mundwinkeln aus.
Sie verändert die Kontur, nicht Farbe oder 3D-Projektion. Keine zusätzlichen Klicks nötig.
Separate Einstiege: [Oberlippe](../upper_lip/README.md),
[Unterlippe](../lower_lip/README.md), [Mundinnenraum](../mouth/README.md).
Originalbild und absolute Bild-/JSON-Pfade werden nun immer gespeichert/ausgegeben.
