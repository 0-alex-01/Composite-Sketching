# Augenbrauen: manueller Warping-Editor

Start im Projektordner:

```powershell
.venv/Scripts/python.exe -m src.warping.eyebrows.editor --image data/segmentation_test/05333.png --select both --arch 0.03 --preview
```

Bildseiten separat mit `--select image-left` / `--select image-right`; gemeinsam mit `--select both`.
Keine verdeckten Punkte ergänzen. Die Fenstertitel führen durch diese Reihenfolge:

1. Innerer Ansatz oben (Nasenseite)
2. Oberer Rand innen bei einem Drittel
3. Oberer Rand Bogenspitze bei zwei Dritteln
4. Äußeres Ende oben
5. Äußeres Ende unten
6. Unterer Rand außen bei zwei Dritteln
7. Unterer Rand innen bei einem Drittel
8. Innerer Ansatz unten (Nasenseite)

Die Kontur muss ohne Selbstkreuzung umlaufen. Am äußeren und inneren Ende obere und untere Kante separat anklicken, keine doppelten Punkte.

| Parameter | Neutral | Bereich / Einheit |
| --- | --- | --- |
| `size` | 1 | 0.8–1.2, Faktor |
| `width`, `height` | 1 | 0.75–1.25, Faktor |
| `tilt_deg` | 0 | −12 bis 12 Grad, positiv im Bild im Uhrzeigersinn |
| `shift_x`, `shift_y` | 0 | Pixel; positiv nach rechts/unten, Bewegung auf 40 % der Merkmalsgröße begrenzt |
| `arch` (Bogenhöhe) | 0 | -0.08 bis 0.08, Anteil der ursprünglichen Breite/Höhe |
| `arch_position` (Bogenspitze versetzen) | 0 | -0.08 bis 0.08, Anteil der ursprünglichen Breite/Höhe |
| `inner_lift` (Inneren Ansatz heben) | 0 | -0.06 bis 0.06, Anteil der ursprünglichen Breite/Höhe |
| `outer_lift` (Äußeres Ende heben) | 0 | -0.06 bis 0.06, Anteil der ursprünglichen Breite/Höhe |
| `inner_thickness` (Dicke innen) | 1 | 0.8 bis 1.2, Faktor |
| `tail_thickness` (Dicke außen) | 1 | 0.8 bis 1.2, Faktor |

`arch`, `inner_lift`, `outer_lift`: positiv nach oben, Anteil der Brauenlänge.
`arch_position`: positiv zur äußeren Seite; bewegt die inneren Konturstationen weich.
`width` ist die Länge entlang der Brauenachse. `height` verändert die Dicke quer
zu dieser Achse und lässt die Mittellinie samt Bogenlage unverändert.
`inner_thickness` und `tail_thickness` ändern die Dicke zusätzlich lokal.
`size` skaliert Länge, Dicke und Bogen gemeinsam. Die Faktoren multiplizieren sich.

Das Mittellinienmodell ersetzt die frühere Skalierung in Bild-X/Y. Alte
Brauenrezepte werden mit dem neuen Modell neu berechnet und liefern daher nicht
exakt dieselben Pixel wie die bereits gespeicherten alten Ergebnisse.
Neue Rezepte dokumentieren `geometry_model: brow_centerline_v2` und `solver_version`.
Siehe [kombinierte Änderungen und Begrenzungen](../KOMBINIERTE_AENDERUNGEN.md).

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
