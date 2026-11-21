# Hals: manueller Warping-Editor

Start im Projektordner:

```powershell
.venv/Scripts/python.exe -m src.warping.neck.editor --image data/segmentation_test/05333.png --select --width 0.9 --preview
```

Die gesamte sichtbare Kontur wird manuell markiert.
Keine verdeckten Punkte ergänzen. Die Fenstertitel führen durch diese Reihenfolge:

1. Oben links unter dem Kiefer
2. Linke Halskontur Mitte
3. Links am Schulteransatz
4. Untere Halsmitte oberhalb des Kragens
5. Rechts am Schulteransatz
6. Rechte Halskontur Mitte
7. Oben rechts unter dem Kiefer
8. Obere Halsmitte unter dem Kinn

Die Kontur muss ohne Selbstkreuzung umlaufen. 

| Parameter | Neutral | Bereich / Einheit |
| --- | --- | --- |
| `size` | 1 | 0.8–1.2, Faktor |
| `width`, `height` | 1 | 0.75–1.25, Faktor |
| `tilt_deg` | 0 | −12 bis 12 Grad, positiv im Bild im Uhrzeigersinn |
| `shift_x`, `shift_y` | 0 | Pixel; positiv nach rechts/unten, Bewegung auf 40 % der Merkmalsgröße begrenzt |
| `upper_width` (Obere Halsbreite) | 1 | 0.8 bis 1.2, Faktor |
| `lower_width` (Untere Halsbreite) | 1 | 0.8 bis 1.2, Faktor |
| `curve` (Seitliche Wölbung) | 0 | -0.08 bis 0.08, Anteil der ursprünglichen Breite/Höhe |

`curve`: positiv nach außen, Anteil Halsbreite.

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
