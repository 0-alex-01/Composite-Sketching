# Lokales Augen-Warping ohne MaskGAN

> Neue L?ufe liegen lokal unter `data/warping/runs/<Branch-Kennung>/`.
> Standard: Ergebnis, Vergleich und zwei JSON-Dateien. Zus?tzliche Diagnosebilder
> gibt es mit `--diagnostics`. ?ltere Beispielpfade unten bezeichnen fr?here L?ufe.
> Details und Auswahl guter Ergebnisse: [gemeinsame Anleitung](../README.md#speichern-und-wiederverwenden).

**Neuer Kontur-Editor:** Für Neigung, Breite, Öffnung, einzelne Lider, Position,
Abstand und Irissteuerung siehe [Kontur-Editor](README.md). Der folgende
Text beschreibt den weiterhin verfügbaren Einzelpunkt-Versuch.

Zunächst getrennt testen: Das Verfahren verformt das Originalbild, ohne neue
Gesichtsdetails zu generieren. Keine zusätzlichen Abhängigkeiten, Modelle oder
Downloads. Originalauflösung und EXIF-Ausrichtung bleiben berücksichtigt.

## Verbessertes Verfahren (Standard: smooth)

- Ein kompaktes radiales Basisfunktionsfeld (Wendland C2) interpoliert den
  bewegten Augenwinkel und stationäre Fixpunkte am Rand und inneren Winkel.
- Das Feld und seine ersten beiden Ableitungen laufen am Einflussrand sowie
  an den Schutzflächen stetig aus. Der Irisschutz hat eine breitere Übergangszone.
- Einmalige kubische Abtastung ersetzt die bisherige bilineare Interpolation.
  Kubische Abtastung kann an Kontrastkanten leicht überschwingen; RGB wird begrenzt.
- Neben der Jacobi-Determinante werden lokale Streckungen geprüft. Zu starke
  Stauchung/Scherung reduziert die Bewegung schrittweise auf 85 Prozent.
  `requested_shift`, `effective_shift` und `motion_scale` dokumentieren dies.
- Irisfläche, innerer Winkel und Bereiche außerhalb des Feldes bleiben fixiert.
  Die Schutzgarantie betrifft Pixel innerhalb der Irisfläche; nahe daran können
  kubische Abtastkerne geschützte Pixel als Nachbarn verwenden.

Die Prüfungen erfolgen auf dem Pixelraster, sind keine mathematische Garantie
für globale Invertierbarkeit und bewerten keine anatomische Plausibilität.
Eine unveränderte Iris begrenzt die mögliche Bewegung: Stärkere Lidänderungen
können nicht beliebig natürlich aussehen, wenn die Iris vollständig fixiert bleibt.

## Start mit Markierungen und Live-Vorschau

Im Projektordner in PowerShell:

```powershell
.venv/Scripts/python.exe -m src.warping.eyes.run_experiment --image data/segmentation_test/05333.png --select --shift-y -6 --preview --compare-legacy
```

Fünf Markierungen im ersten Fenster:

1. Äußerer Augenwinkel (Schläfenseite), direkt am Zusammentreffen der Lider.
2. Innerer Augenwinkel (Nasenseite).
3. Iriszentrum.
4. Irisrand: Abstand zum Zentrum bestimmt den geschützten Kreis. Ganze Iris einschließen.
5. Rand der Umgebung: Abstand zum äußeren Winkel bestimmt den Einflussradius.
   Bei 1024×1024 etwa 40–60 Pixel als Ausgangspunkt; Augenbraue möglichst aussparen.

Danach zeigt `--preview` einen vergrößerten Original-/Ergebnisvergleich mit Reglern
für X, Y und Einflussradius. Der Titel zeigt die tatsächlich angewandte Bewegung.
**Übernehmen** speichert das Ergebnis; Schließen ohne Übernehmen bricht ab.
Eine größere Umgebung verteilt die Verformung weiter, kann aber andere Strukturen
bewegen. Augenbrauen sind nicht automatisch semantisch geschützt.

Bei nichtinteraktivem Matplotlib-Backend vorher in PowerShell:

```powershell
$env:MPLBACKEND = 'TkAgg'
```

Negative Y-Werte bewegen nach oben. Alle Werte sind Pixel der Originalauflösung:
6 Pixel auf 1024×1024 entsprechen ungefähr 3 Pixeln auf 512×512.

## Vorhandene Auswahl weiterverwenden

```powershell
.venv/Scripts/python.exe -m src.warping.eyes.run_experiment --image data/segmentation_test/05333.png --points data/warping/results/20261116T095145_889393Z/05333/points.json --shift-y -6 --preview --compare-legacy
```

Die JSON-Datei ist bildgebunden. Für andere Bilder neu markieren. Manuelle Dateien
benötigen `outer_corner`, `inner_corner`, `iris_center` (je [x,y]), `iris_radius`
und `support_radius`. Gespeicherte Dateien enthalten zusätzlich Bildfingerabdruck
und Abmessungen. Das alte Verfahren bleibt mit `--method legacy` ausführbar.

## Ausgaben

Jeder Lauf erstellt einen neuen Ordner unter `data/warping/results`:

- `comparison.png`: Original, Ergebnis und Differenz ×4 auf Originalauflösung.
- `eye_comparison.png`: vergrößerter Ausschnitt; mit `--compare-legacy` zusätzlich
  das alte Verfahren. Die Titel nennen die jeweilige Bewegung: Bei automatischer
  Begrenzung sind alte und neue Bewegung möglicherweise unterschiedlich!
- `selection.png`: Fixpunkte, geschützte Iris und Einflusskreis am effektiven Ziel.
- `original.png`, `result.png`, `edit_mask.png`, `difference_x4.png`.
- `points.json` und `run.json`: reproduzierbare Auswahl, Methode, angeforderte und
  tatsächliche Bewegung, lokale Streckung und Pixelschutz.
- Optional `legacy_result.png`, `legacy_run.json`; bei Ablehnung des alten
  Verfahrens stattdessen `legacy_rejected.txt`.

Die Bearbeitungsmaske zeigt eine nichtverschwindende Abtastverschiebung; nicht
jeder Pixel darin muss seinen Farbwert ändern. Die Ausschnittvergrößerung nutzt
Nearest Neighbor, damit sie keine zusätzliche Glättung für den Vergleich erzeugt.

## Muss Warping manuell sein?

Nein. Manuell ist hier die Auswahl anatomischer Kontrollpunkte, nicht die
Berechnung. Gespeicherte Punkte lassen sich bereits ohne Interaktion verwenden.
Ein späterer Landmark-/Irisdetektor kann dasselbe JSON-Schema liefern. Die
vorhandene semantische Augensegmentierung erkennt allerdings keine separate Iris.
Eine automatische Auswahl müsste daher zusätzlich validiert werden. Das Modul
enthält derzeit **keine automatische Landmark- oder Iriserkennung**.

## Vergleich und Grenzen

Zuerst Bewegung 0, dann kleine Änderungen beider Augen aus demselben Original
vergleichen. Irisdetails, Lidform, gedehnte Haut und Übergänge separat bewerten.
Die zweite vorhandene Auswahl markiert einen anderen Punkt als die erste;
Unterschiede zwischen diesen Läufen entstehen daher nicht nur durch die Stärke.

Warping erzeugt keine neuen sichtbaren Flächen und modelliert keine 3D-Anatomie.
Es bleibt ein geometrisches Verfahren. Erst danach über eine Ergänzung durch
MaskGAN oder einen anderen Generator entscheiden. Keine wiederholte Verformung
bereits interpolierter Ergebnisse: immer vom Original ausgehen.

## Tests

```powershell
.venv/Scripts/python.exe -m unittest discover -s tests -p test_warping.py -v
```

Geprüft werden Nullbewegung, Zielposition bei kleinen Bewegungen, Irisschutz,
Pixelschutz außerhalb des Feldes, kubische Abtastung, diagonale Bewegung,
Begrenzung starker Verformungen und Verfügbarkeit des alten Verfahrens.
