# Manuelle Farb- und Maskenbearbeitung

Die lokale Oberfläche bietet Farbkorrektur für Iris, Haare, Haut und Bart sowie
automatische und manuell editierbare Masken. Sie lässt sich unabhängig vom
Sprachmodell verwenden.

- [Bart- und Schnurrbartmasken](BEARD_SEGMENTATION.md): vorhandene Haare erkennen oder eine Bearbeitungsfläche zum Hinzufügen erstellen.
- [Generative Bearbeitung](INPAINTING.md): Bart- und Frisuraufträge als Colab-Pakete ausführen.
- [GPU-Dienst verbinden](DIRECT_GPU.md): Bild, Maske und Ergebnis direkt zwischen Browser und SDXL übertragen.
- [Sprachsteuerung und JSON-Aufträge](../face_actions/README.md): Werkzeugaufträge prüfen und ausführen.

Masken werden als Graustufenwerte übertragen; die farbige Canvas-Vorschau dient
ausschließlich der Anzeige. Pinsel, Radierer und Maskenimport bearbeiten dieselben
Werte, die für Farbe und Inpainting verwendet werden.

## Starten

Im Projektordner mit der normalen Projektumgebung starten:

```powershell
.venv/Scripts/python.exe -m src.appearance
```

Die Seite öffnet sich unter **http://127.0.0.1:8766**. Falls der Browser nicht
automatisch erscheint, diese Adresse aufrufen. Der bisherige Browsereditor kann
unabhängig auf Port 8765 weiterlaufen. Kein Sprachmodell wird geladen.

```powershell
.venv/Scripts/python.exe -m src.appearance --no-browser --port 8766 --workspace .cache/appearance
```

## Ausprobieren

1. Ein Bild mit genau einem gut sichtbaren Gesicht auswählen.
2. Iris, Haare, Haut oder Bart auswählen und **Maske automatisch bestimmen** drücken.
   Bei der Iris vorher beide Augen, bildlinks oder bildrechts wählen.
3. Die rote Maske prüfen. Mit dem Pinsel ergänzen, mit **Radieren** verkleinern.
   Schwarz schützt Pixel; Weiß erlaubt die volle Änderung; Grau blendet sie ein.
   Freie Bereiche werden manuell markiert. Beim Bart ist automatische Erkennung
   vorhandener Haare möglich. Zum Hinzufügen **Fläche zum Hinzufügen erstellen**
   verwenden oder eine Fläche zeichnen; anschließend als Colab-Testpaket exportieren.
4. Zielfarbe, Farbanteil, Helligkeit und Sättigung einstellen. **Farbe anwenden**.
5. Original, Ergebnis und verstärkte Differenz vergleichen; Ergebnis oder ZIP
   herunterladen. Messwerte beziehen sich auf den aktuellen Bearbeitungsschritt,
   die große Differenzansicht auf das hochgeladene Original.
6. Für einen weiteren Bereich **Ergebnis als Arbeitsbild übernehmen** drücken.
   Dadurch wird die Maske geleert. Ohne Übernahme wird jede neue Einstellung
   erneut vom bisherigen Arbeitsbild berechnet, damit Reglervergleiche fair bleiben.
7. **Zum Original** setzt das Arbeitsbild zurück. Bereits gespeicherte Ergebnisse
   werden nicht gelöscht. Ein Seitenneuladen erfordert eine neue Bildauswahl.

Geeignete erste Versuche: nur das bildrechte Auge leicht blauer; Haare etwas
brauner; Haut bei Farbanteil 0 um 3 Helligkeitseinheiten aufhellen; eine manuell
ergänzte Maske radieren und die Differenz außerhalb prüfen. Dunkle Haare stark
aufzuhellen erzeugt keine fehlende Haartextur und kann unnatürlich aussehen.

Die Dateien liegen unter `.cache/appearance/<Bild-ID>/runs/<Lauf-ID>/`:
`original.png`, `base.png`, `mask.png`, `overlay.png`, `result.png`,
`difference.png`, `step_difference.png`, `comparison.png`, `request.json`,
`metrics.json` und `bundle.zip`. Es gibt keine automatische Bereinigung.

## Bausteine und Entscheidungen

- `colors.py`: NumPy-Umsetzung von sRGB ↔ CIELAB. Farbe und Helligkeit werden
  getrennt eingestellt. Die Option „Helligkeit erhalten“ erhält den L*-Kanal vor
  der Rückumrechnung; RGB-Gamut-Clipping kann ihn leicht beeinflussen. Bei
  ausgeschalteter Option wird die Helligkeit zum Ziel verschoben, statt alle
  Texturkontraste auf einen konstanten Wert zu setzen. Außerhalb der Maske
  bleiben RGB-Pixel exakt erhalten. Neutralstellung erzeugt exakt die Eingabe.
- `masks.py`: Iris aus den 478 MediaPipe-Landmarken, am Lidpolygon abgeschnitten.
  Links/rechts wird anhand der Bildkoordinaten sortiert. Die Pupille ist eine
  einstellbare geometrische Aussparung (kein separater Pupillendetektor).
  Sehr helle Reflexe werden ausgespart. Weiche Ränder wachsen nie über die
  ursprüngliche freigegebene Maske hinaus.
- Haare und Haut verwenden den vorhandenen Facer/FaRL-Segmentierer auf CPU.
  Modelle werden erst auf Anforderung geladen und anschließend wiederverwendet.
  Haut umfasst Gesicht, Nase, Ohren und Hals, nicht Lippen und Augenklassen.
  Der FaRL-Klassensatz enthält weder Bart noch Iris. Bartmasken verwenden deshalb
  einen separaten YOLO-Checkpoint mit echter Bartklasse; siehe die oben verlinkte
  Modelldokumentation. Schnurrbart-Teilbereiche und Lippenschutz nutzen MediaPipe.
- Die Hauptumgebung benötigt NumPy und Pillow; automatische Haar-/Hautmasken
  verwenden zusätzlich die vorhandenen Torch-/Facer-Abhängigkeiten. MediaPipe
  läuft bei Bedarf als Unterprozess in `src/landmarks/.venv`. Fehlende Modelle
  werden verständlich gemeldet; MediaPipe-Setup: `python -m src.landmarks.setup`.
  Facer kann beim ersten Gebrauch Gewichte herunterladen.
- `service.py`: serialisierte Hintergrundaufträge, Bildbindung per Hash,
  Arbeitsbildrevision und gespeicherte Parameter. Fehler erzeugen keinen neuen
  gültigen Ergebnisverweis. Doppelklicks werden abgewiesen. Unterschiedliche
  Bild-/Maskengrößen werden nicht still skaliert.
- Der lokale Server akzeptiert ausschließlich lokale Hosts/Origins und
  festgelegte Artefaktdateien. Bilder bis 20 MB / acht Millionen Pixel.
  Der Ablauf ist für lokale Einzelplatztests, nicht als Mehrbenutzerserver gedacht.

## Prüfungen und Grenzen

```sh
python -m unittest tests.test_appearance tests.test_segmentation tests.test_mediapipe_landmarks
```

Die Tests prüfen Farbneutralität, Maskenverarbeitung, Pixelschutz, Bildrevisionen
und HTTP-Export. Automatische Masken müssen visuell geprüft werden. Die Tests
messen weder die Segmentierungsgenauigkeit noch die Qualität generierter Bilder.
Bartentfernung und neue Frisuren benötigen das separate
[Inpainting-Backend](INPAINTING.md).
