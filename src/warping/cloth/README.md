# Kragenbereich: manueller Warping-Editor

Start im Projektordner:

```powershell
.venv/Scripts/python.exe -m src.warping.cloth.editor --image data/segmentation_test/05333.png --select --collar-width 1.1 --preview
```

Die gesamte sichtbare Kontur wird manuell markiert.
Keine verdeckten Punkte ergänzen. Die Fenstertitel führen durch diese Reihenfolge:

1. Kragen äußerer Rand links oben
2. Kragen äußerer Rand links unten
3. Kragen äußerer Rand unten Mitte
4. Kragen äußerer Rand rechts unten
5. Kragen äußerer Rand rechts oben
6. Kragenöffnung rechts oben
7. Kragenöffnung tiefster Punkt Mitte
8. Kragenöffnung links oben

Die Kontur muss ohne Selbstkreuzung umlaufen. Nur den zusammenhängenden Kragenbereich markieren, nicht die gesamte Kleidung. Der Umlauf folgt außen von links nach rechts und innen zurück.

| Parameter | Neutral | Bereich / Einheit |
| --- | --- | --- |
| `size` | 1 | 0.8–1.2, Faktor |
| `width`, `height` | 1 | 0.75–1.25, Faktor |
| `tilt_deg` | 0 | −12 bis 12 Grad, positiv im Bild im Uhrzeigersinn |
| `shift_x`, `shift_y` | 0 | Pixel; positiv nach rechts/unten, Bewegung auf 40 % der Merkmalsgröße begrenzt |
| `collar_width` (Kragenöffnung Breite) | 1 | 0.8 bis 1.2, Faktor |
| `collar_depth` (Kragenausschnitt Tiefe) | 0 | -0.08 bis 0.08, Anteil der ursprünglichen Breite/Höhe |
| `left_lift` (Kragen links heben) | 0 | -0.06 bis 0.06, Anteil der ursprünglichen Breite/Höhe |
| `right_lift` (Kragen rechts heben) | 0 | -0.06 bis 0.06, Anteil der ursprünglichen Breite/Höhe |

`collar_depth`: positiv nach unten, Anteil Kragenhöhe. `left_lift`/`right_lift`: positiv nach oben, Anteil Kragenbreite.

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
