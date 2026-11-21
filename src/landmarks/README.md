# Automatische Landmarken mit MediaPipe

Eigener Bereich für MediaPipe Face Landmarker, getrennt von FACER-Segmentierung
und Warping-Mathematik. Die Laufzeit ist bereits in `src/landmarks/.venv`
eingerichtet; das offizielle Modell liegt lokal unter `models/face_landmarker.task`.
Die Hauptumgebung benötigt kein zusätzlich installiertes MediaPipe.

## Start ohne Parameter

Im Projektordner starten:

```powershell
.venv/Scripts/python.exe -m src.landmarks
```

1. Bild im Dateidialog auswählen.
2. MediaPipe erkennt das Gesicht und 478 Landmarken automatisch.
3. Die Kontrollansicht zeigt links die Rohpunkte und rechts die für das
   ausgewählte Warping-Merkmal umgerechneten Kontrollpunkte.
4. Bereich und bei Augen/Brauen die Bildseite auswählen. **Im Warping testen**
   startet den vorhandenen Plot mit diesen Punkten und neutralen Formreglern.
5. Im Warping-Plot ändern und **Übernehmen** wählen. Dort werden Original,
   Ergebnis, Vergleich, `edit.json` und `run.json` wie bisher gespeichert.

Die Landmarken werden vor der Kontrollansicht gespeichert. Schließen der
Kontrollansicht beendet den Lauf ohne zusätzliche Warping-Ausgabe.
Die Punkte sind Schätzungen: Lage und Reihenfolge vor dem Warping kontrollieren.
Der neue Dialog verändert die Punkte noch nicht durch Ziehen. Für falsche
Punkte den bisherigen manuellen Warping-Start verwenden oder die bildgebundene
`edit.json` korrigieren und erneut laden.

## Umfang

| Bereich | Automatischer Adapter |
| --- | --- |
| Augen | Zwei Winkel und je drei Ober-/Unterlidpunkte bei 25/50/75 % der lokalen Augenachse; Iriszentrum und geschätzter Radius. |
| Augenbrauen | Acht Punkte: obere und untere Ränder, innen/außen sowie Zwischenpunkte. |
| Nase | Elf Kontrollpunkte mit ausdrücklich angenäherten Rücken-/Spitzen-/Flügelpunkten und Nasenlochzentren. Sichtprüfung erforderlich. |
| Lippen | Zwölf Punkte passend zum gemeinsamen Lippeneditor. Dieselbe Bezugsgeometrie wird für Oberlippe, Unterlippe und Mundinnenraum exportiert. |
| Hals | Vorerst ausgenommen. |
| Ohren | Weiterhin manuell; kein Ohrmodell hinzugefügt. |
| Haare, Gesichtskontur mit Haaransatz, Kragen | Noch kein automatischer Adapter. Ein Stirnpunkt im Gesichtsmesh ersetzt keinen erkannten Haaransatz. |

Links/rechts wird anhand der tatsächlich erkannten Bildkoordinaten zugeordnet.
Die MediaPipe-Gruppen werden nicht ungeprüft anatomisch oder gespiegelt benannt.
EXIF-Drehung wird vor der Erkennung angewandt. Die Umrechnung lautet
`x_pixel=x_normalisiert*Bildbreite`, `y_pixel=y_normalisiert*Bildhöhe`.
Vorhersagen außerhalb des Bildes werden nicht still auf den Bildrand geklemmt.
Die rohe Z-Koordinate wird protokolliert; das bestehende Warping verwendet nur X/Y.

Die vorhandenen Editorprüfungen kontrollieren die exportierten Punkte.
Unpassende/geschlossene Augenkonturen oder Punkte außerhalb des Bildes werden
mit Begründung in `report.json` aufgeführt. Bei einem gültigen und einem
ungültigen Auge kann die gültige Seite separat bearbeitet werden. Eine nicht
verfügbare Bildseite lässt sich in der Kontrollansicht nicht starten.
Geometrisch gültig bedeutet nicht, dass eine verdeckte Struktur wirklich sichtbar
oder anatomisch exakt erkannt wurde. Das Modell liefert hier keinen verwerteten
Sichtbarkeitswert pro Kontrollpunkt.

## Dateien und Terminalausgabe

Standardziel: `data/landmarks/runs/<UTC-Zeitstempel>/<Bildname>/`.
Jeder Lauf erhält einen eigenen Ordner; vorhandene Läufe werden nicht überschrieben.

```text
original.png               EXIF-korrigiertes RGB-Original
landmarks.png              alle 478 Rohpunkte
mapped_features.png        vergrößerte Übersicht der vier Merkmalsgruppen
landmarks.json             Rohpunkte XYZ/XY, Modellhash, Gesichtsauswahl, Bildfingerabdruck
report.json                gültige Regionen, abgelehnte Regionen und Begründungen
eyes/edit.json             kompatibles Rezept für den Augeneditor
eyes/landmarks.png         Augenpunkte und Irisradius
eyebrows/edit.json         analog für Brauen
nose/edit.json             analog für Nase
lips/edit.json             analog für beide Lippen
upper_lip/edit.json        analog für Oberlippe
lower_lip/edit.json        analog für Unterlippe
mouth/edit.json            analog für Mundinnenraum
```

Rezepte und Kontrollbilder entstehen nur für geometrisch gültige Merkmale.
Die absoluten Pfade werden im Terminal ausgegeben. Die erkannten Punkte sind in
den Rezepten als `mediapipe_mesh_estimate` und mit `mapping_version: 1` markiert.
Irisradius ist eine Schätzung aus vier Irisrandpunkten, kein gemessener 3D-Radius.

Beispiel ohne Fenster, nur Erkennung und Export:

```powershell
.venv/Scripts/python.exe -m src.landmarks --image data/segmentation_test/05333.png
```

Mit Kontrollansicht oder direktem Einstieg in den vorhandenen Warping-Plot:

```powershell
.venv/Scripts/python.exe -m src.landmarks --image data/segmentation_test/05333.png --show
.venv/Scripts/python.exe -m src.landmarks --image data/segmentation_test/05333.png --warp nose
```

Ein exportiertes Rezept lässt sich unabhängig davon im bisherigen Editor laden:

```powershell
.venv/Scripts/python.exe -m src.warping nose --image PFAD/original.png --edit PFAD/nose/edit.json --preview
```

Weitere Optionen: `--features nose lips eyes`, `--side image-right`,
`--output PFAD` und `--model PFAD`. Bei mehreren erkannten Gesichtern wird keines
stillschweigend ausgewählt: `--face-index 0`, `1`, … ist dann erforderlich.
Die Modellkonfiguration erkennt höchstens zehn Gesichter pro Bild.

## Zuordnung und Nasennäherungen

Die vollständige Zuordnung steht in [mapping.py](mapping.py).
Die Augenketten werden entlang der jeweiligen Winkelachse abgetastet, damit die
Punkte zur erwarteten Reihenfolge unseres Augeneditors passen.

Die zwölf Lippenpunkte stammen aus den MediaPipe-Indizes
`61,40,37,0,267,270,291,321,17,91,13,14` und werden gegebenenfalls nach Bildseite
umgeordnet. Die Nasenkontrolle verwendet für Wurzel, Rücken, Spitze, Flügel
und Unterkante `168,196,419,45,4,275,48,278,2`.
Die beiden Nasenlochpunkte sind Mittelpunkte aus `97/98` und `326/327`.
Diese Mittelpunkte sind **keine direkt erkannten Nasenlochzentren**.
Gerade bei Bart, Verdeckung oder schräger Ansicht ist manuelle Korrektur nötig.
Eine spätere Verfeinerung anhand der FACER-Nasenmaske bleibt möglich.

## Einrichtung auf einem anderen Rechner

Python 3.12 und `uv` verwenden. Im Projektordner:

```powershell
.venv/Scripts/python.exe -m src.landmarks.setup
```

Dieser explizite Einrichtungsschritt installiert die separate Umgebung anhand
von [pyproject.toml](pyproject.toml) und [uv.lock](uv.lock) und lädt das offizielle
Modell herunter. Normale Erkennung lädt keine Gewichte aus dem Internet nach.
Verwendet wird MediaPipe **1.2.3**, CPU und der Task-Modellstand **float16/1**.

Modell-SHA256:
`64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff`.
Der Standardmodellhash wird beim Laden geprüft. Modellgewichte und generierte
Ergebnisse sind Git-ignoriert; Quellen, Lockdatei und Modellmanifest werden erfasst.

## Prüfstand

- Automatisierte Tests ohne Downloads: Adapterreihenfolge, Bildseiten bei Spiegelung,
  geschlossene Augen, ungültige Punkte, EXIF, mehrere Gesichter, JSON-/Bildexport,
  Kontrollansicht und Laden der Rezepte in alle sieben bestehenden Editor-Einstiege.
- Dieselben Tests laufen in Haupt- und separater MediaPipe-Umgebung.
- Echte Inferenz wurde auf `05333`, `05102`, `05988`, `05370`, `05797`, `05960`
  getestet. Auf allen sechs Bildern entstand eine Erkennung. Auf `05370` wurden
  beide geschlossenen Augenkonturen abgelehnt, auf `05102` eine Augenseite.
- Nasenbreite (`width=0.9`), Lippendicke (oben/unten je `1.15`) und Augengröße
  (`size=1.1`, Iris-Modus `follow`) wurden mit den automatisch exportierten Punkten
  auf diesen Bildern geprüft: 17 erfolgreiche Warping-Läufe, fünf davon mit
  Augen (auf `05370` ausgelassen). Bildläufe und Zusammenfassung
  liegen lokal unter `data/landmarks/runs/`; die eingesetzten Zahlenwerte und die
  erreichte Stärke stehen in den jeweiligen `warping_checks`-Ordnern.
- Die Fenster-Callbacks werden ohne sichtbares Desktopfenster getestet. Ein
  manueller Test des sichtbaren Datei-/Plotdialogs ist noch offen.

```powershell
.venv/Scripts/python.exe -m unittest discover -s tests -p test_mediapipe_landmarks.py -v
```

Quellen: [MediaPipe Face Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker?tab=Python),
[offizielle Kontur-/Irisdefinitionen](https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/tasks/python/vision/face_landmarker.py),
[offizielles Modellbundle](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task).
