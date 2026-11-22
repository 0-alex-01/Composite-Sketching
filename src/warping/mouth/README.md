# Mundinnenraum: manueller Editor

```powershell
.venv/Scripts/python.exe -m src.warping.mouth.editor --image data/segmentation_test/05102.png --select --opening 1.15 --preview
```

Alle zwölf Punkte des [Lippeneditors](../lips/README.md) in derselben Reihenfolge
markieren. Die umgebende Mundgeometrie wird benötigt, auch wenn nur ein Teil
verändert wird. Keine Punkte auf verdeckten Konturen erfinden.

Der Mundinnenraum wird zusammen mit den angrenzenden Lippen verändert, damit kein Spalt zwischen den Segmenten entsteht. `opening` skaliert nur einen vorhandenen sichtbaren Mundspalt; ein geschlossener Mund wird abgelehnt. Keine neuen Zähne oder Innenflächen entstehen.

Verfügbare Zahlenregler: `opening`, `width`, `corner_lift`, `left_lift`, `right_lift`, `tilt_deg`, `shift_x`, `shift_y`.
Dicken, Fülle, Breite und Öffnung sind Faktoren mit Neutralwert 1.
Hebungen und Verschiebungen sind bei 0 neutral. Hebungen sind Anteile der
ursprünglichen Mundbreite; `cupid_lift` ist ein Anteil der Lippenhöhe.
`tilt_deg` ist in Grad (positiv im Uhrzeigersinn),
`shift_x/y` sind Pixel (positiv nach rechts/unten).
Positives `cupid_lift` hebt den Amorbogen.
Fülle links/rechts bezieht sich auf die Bildseite, unabhängig von Spiegelung.
`--help` zeigt die zugehörigen CLI-Flags mit Bindestrichen.
Die Wertebereiche entsprechen den Reglern im [Lippenmodell](../lips/parameters.py).

Mit `--edit PFAD/edit.json` die Annotation wiederverwenden. Der Rezepttyp
ist an diesen Editor gebunden; ein Rezept des gemeinsamen Lippeneditors kann
nicht unverändert als Rezept dieses Editors geladen werden.
`--protect ANZAHL` markiert zusätzliche Schutzpolygone.
Original, Ergebnis, Vergleich und beide JSON-Dateien werden gespeichert;
die absoluten Bild- und JSON-Pfade erscheinen im Terminal.
