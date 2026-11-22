# Haarkontur: manueller Warping-Editor

Start im Projektordner:

```powershell
.venv/Scripts/python.exe -m src.warping.hair.editor --image data/segmentation_test/05333.png --select --top-height 1.08 --preview
```

Die gesamte sichtbare Kontur wird manuell markiert.
Keine verdeckten Punkte ergänzen. Die Fenstertitel führen durch diese Reihenfolge:

1. Außenkontur links unten an der Schläfe
2. Außenkontur links Mitte
3. Außenkontur links oben
4. Außenkontur oben Mitte
5. Außenkontur rechts oben
6. Außenkontur rechts Mitte
7. Außenkontur rechts unten an der Schläfe
8. Haaransatz rechts
9. Haaransatz mittig rechts
10. Haaransatz Mitte
11. Haaransatz mittig links
12. Haaransatz links

Die Kontur muss ohne Selbstkreuzung umlaufen. Diese Kontur beschreibt eine zusammenhängende Haarkappe mit sichtbarem Haaransatz; für offene, getrennte oder verdeckte Haarflächen ist dieses Modell nicht geeignet.

| Parameter | Neutral | Bereich / Einheit |
| --- | --- | --- |
| `size` | 1 | 0.8–1.2, Faktor |
| `width`, `height` | 1 | 0.75–1.25, Faktor |
| `tilt_deg` | 0 | −12 bis 12 Grad, positiv im Bild im Uhrzeigersinn |
| `shift_x`, `shift_y` | 0 | Pixel; positiv nach rechts/unten, Bewegung auf 40 % der Merkmalsgröße begrenzt |
| `left_volume` (Volumen links) | 1 | 0.85 bis 1.15, Faktor |
| `right_volume` (Volumen rechts) | 1 | 0.85 bis 1.15, Faktor |
| `top_height` (Oberes Volumen) | 1 | 0.85 bis 1.15, Faktor |
| `hairline_lift` (Haaransatz heben) | 0 | -0.08 bis 0.08, Anteil der ursprünglichen Breite/Höhe |
| `hairline_curve` (Haaransatz Wölbung) | 0 | -0.06 bis 0.06, Anteil der ursprünglichen Breite/Höhe |

`hairline_lift` und `hairline_curve`: positiv nach oben, Anteil der sichtbaren Haarhöhe.

Mit `--protect 2` vor der Vorschau zwei Schutzpolygone markieren, zum Beispiel um
Augen/Nase/Mund beziehungsweise Schmuck. Je Polygon Randpunkte anklicken und
mit Enter abschließen. Alternativ bildgebundene Schutzpolygone über
`--protection PFAD/protection.json` laden. Schutz kann die erreichbare Stärke begrenzen.


`--help` zeigt alle Zahlenregler. `--edit PFAD/edit.json` lädt die manuelle
Annotation mit demselben Original, ohne neue Klicks. Zusätzliche Zahlenwerte
überschreiben gespeicherte Parameter. Die Vorschau speichert erst bei **Übernehmen**.
Standardausgabe: `original.png`, `result.png`, `comparison.png`, `edit.json`,
`run.json`; absolute Bild- und JSON-Pfade erscheinen im Terminal.
Details: [gemeinsame Anleitung](../README.md).

Geprüfte Rastergrenzen schützen vor starken lokalen Stauchungen, garantieren aber
keine anatomische Plausibilität. Es entstehen keine neuen Texturen oder verdeckten
Flächen. Die Regler sind für moderate 2D-Änderungen vorgesehen.
