# Gesichtskontur: manueller Warping-Editor

Start im Projektordner:

```powershell
.venv/Scripts/python.exe -m src.warping.face.editor --image data/segmentation_test/05333.png --select --jaw-width 1.08 --preview
```

Die gesamte sichtbare Kontur wird manuell markiert.
Keine verdeckten Punkte ergänzen. Die Fenstertitel führen durch diese Reihenfolge:

1. Haaransatz Mitte
2. Stirnkontur links oben
3. Linke Schläfe
4. Linke Wange breiteste Stelle
5. Linker Kieferwinkel
6. Kinn links
7. Kinn tiefster Punkt Mitte
8. Kinn rechts
9. Rechter Kieferwinkel
10. Rechte Wange breiteste Stelle
11. Rechte Schläfe
12. Stirnkontur rechts oben

Die Kontur muss ohne Selbstkreuzung umlaufen. 

| Parameter | Neutral | Bereich / Einheit |
| --- | --- | --- |
| `size` | 1 | 0.8–1.2, Faktor |
| `width`, `height` | 1 | 0.75–1.25, Faktor |
| `tilt_deg` | 0 | −12 bis 12 Grad, positiv im Bild im Uhrzeigersinn |
| `shift_x`, `shift_y` | 0 | Pixel; positiv nach rechts/unten, Bewegung auf 40 % der Merkmalsgröße begrenzt |
| `forehead_width` (Stirnbreite) | 1 | 0.85 bis 1.15, Faktor |
| `temple_width` (Schläfenbreite) | 1 | 0.85 bis 1.15, Faktor |
| `cheek_width` (Wangenbreite) | 1 | 0.85 bis 1.15, Faktor |
| `jaw_width` (Kieferbreite) | 1 | 0.85 bis 1.15, Faktor |
| `chin_width` (Kinnbreite) | 1 | 0.8 bis 1.2, Faktor |
| `chin_length` (Kinnlänge) | 0 | -0.08 bis 0.08, Anteil der ursprünglichen Breite/Höhe |
| `chin_shift` (Kinnversatz) | 0 | -0.06 bis 0.06, Anteil der ursprünglichen Breite/Höhe |
| `left_width` (Bildlinke Breite) | 1 | 0.9 bis 1.1, Faktor |
| `right_width` (Bildrechte Breite) | 1 | 0.9 bis 1.1, Faktor |

`chin_length`: positiv nach unten, Anteil Gesichtshöhe. `chin_shift`: positiv nach rechts, Anteil Gesichtsbreite. Breitenregler verändern die benannten Konturpunkte.

Mit `--protect 2` vor der Vorschau zwei Schutzpolygone markieren, zum Beispiel um
Augen/Nase/Mund beziehungsweise Schmuck. Je Polygon Randpunkte anklicken und
mit Enter abschließen. Alternativ bildgebundene Schutzpolygone über
`--protection PFAD/protection.json` laden. Schutz kann die erreichbare Stärke begrenzen.
Für Konturänderungen innere Gesichtsmerkmale ausdrücklich schützen; ohne Schutz werden sie vom glatten Verformungsfeld mitbewegt.

`--help` zeigt alle Zahlenregler. `--edit PFAD/edit.json` lädt die manuelle
Annotation mit demselben Original, ohne neue Klicks. Zusätzliche Zahlenwerte
überschreiben gespeicherte Parameter. Die Vorschau speichert erst bei **Übernehmen**.
Standardausgabe: `original.png`, `result.png`, `comparison.png`, `edit.json`,
`run.json`; absolute Bild- und JSON-Pfade erscheinen im Terminal.
Details: [gemeinsame Anleitung](../README.md).

Geprüfte Rastergrenzen schützen vor starken lokalen Stauchungen, garantieren aber
keine anatomische Plausibilität. Es entstehen keine neuen Texturen oder verdeckten
Flächen. Die Regler sind für moderate 2D-Änderungen vorgesehen.
