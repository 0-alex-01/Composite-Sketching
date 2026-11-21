# Hintergrund und Nachbarn schützen

Der Hintergrund erhält keine eigene Verformung: Das vorgesehene Verhalten ist
Schutz vorhandener Pixel. Es werden keine freigelegten Bildteile rekonstruiert.

```powershell
.venv/Scripts/python.exe -m src.warping.background.editor --image data/segmentation_test/05333.png --select 2
```

Pro Polygon mindestens drei Randpunkte umlaufend anklicken und mit Enter
abschließen. Keinen doppelten Schlusspunkt setzen. Fenster schließen bricht ab.
Nur die Fläche innerhalb jedes Polygons wird geschützt; bei einem Hintergrund
rund um einen Kopf mehrere Teilpolygone ohne Loch verwenden.

Das Original und die bildgebundene `protection.json` werden gespeichert;
ihre absoluten Pfade erscheinen im Terminal. Wiederverwenden zum Beispiel mit:

```powershell
.venv/Scripts/python.exe -m src.warping.face.editor --image data/segmentation_test/05333.png --select --jaw-width 1.08 --protection PFAD/protection.json --preview
```

Alternativ in jedem gemeinsamen Editor direkt `--protect 2` verwenden.
Die Polygone landen dann in dessen `edit.json` und bleiben beim Laden erhalten.
Die Augen verwenden weiterhin ihren eigenen Editor und Iris-/Fixpunktschutz;
die neuen Polygon-CLI-Optionen gelten für die gemeinsamen Editoren.
