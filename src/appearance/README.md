# Manuelle Tests für Farbe, Iris und Masken

**1. Dezember:** [Bart-/Haarerkennung mit Maskenprüfung](DETECTION_REVIEW_2026-12-01.md)
und [getrennt testbarer Qwen-/JSON-Auftrag](../face_actions/README.md).
Der manuelle Weg bleibt ohne LLM nutzbar. Neue Arbeiten liegen auf
`feature/appearance-validation-actions`.

Aktuelle Korrektur: [Vollbartfläche, passende Prompts und Gesichtsausschnitt](FULL_BEARD_UPDATE_2026-12-01.md).

Basisstand: 28. November 2026. Eigenständiger manueller Testweg ohne LLM oder API-Key;
seit 1. Dezember mit optionalem, getrenntem Qwen-Prüfbereich.
Entwicklungsbasis ist der UI-Branch. `main` wird weder ausgecheckt noch verändert.

Branches: `feature/appearance-colors` enthält die Farb-/Maskenoberfläche;
`feature/appearance-inpainting` baut darauf auf und ergänzt Bart-/Frisurpakete,
Colab-Notebook und Ergebnisimport. Im zweiten Branch sind beide Erweiterungen
gemeinsam verfügbar. Anleitung: [Inpainting ohne LLM](INPAINTING.md).

**Direkt aus dem Browser:** Das Inpainting-Panel kann jetzt einen geladenen
SDXL-GPU-Dienst verbinden. Bild, Maske und Ergebnis werden automatisch übertragen;
kein manueller ZIP-Austausch nötig. [Einrichtung und Prüfgrenzen](DIRECT_GPU.md).
Server neu starten, Browser mit `Strg+F5` aktualisieren und das neue
`appearance_gpu_service.ipynb` über den Link im Panel herunterladen.

**Neu am 30. November:** [Schnurrbartkonturen und Flächen zum Hinzufügen](BEARD_MASKS_UPDATE_2026-11-30.md).
Die rechteckige Schnurrbartbegrenzung ist entfernt. Für **Schnurrbart hinzufügen**
oder **Bart hinzufügen** lässt sich nun auch auf bartloser Haut eine abgerundete,
größenverstellbare Bearbeitungsfläche aus den Gesichtslandmarken erstellen.

**Neu am 29. November:** [Automatische Bart-/Schnurrbartsegmentierung](BEARD_SEGMENTATION.md)
mit einem vortrainierten YOLO-Modell auf CPU. Im Bereich **Bart / Schnurrbart**
kann jetzt eine automatische, weiter editierbare Maske erstellt werden.

**Korrektur vom 29. November:** Automatische Masken werden jetzt unabhängig von
der Canvas-Vorschau als Graustufenwerte übertragen. Ein Masken-Download ist
zum Anwenden der Farbe nicht nötig. Nach dem Update Server neu starten und
Browser mit `Strg+F5` neu laden. [Fehlerursache und Prüfung](MASK_TRANSFER_FIX_2026-11-29.md).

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

```powershell
.venv/Scripts/python.exe -m unittest tests.test_appearance tests.test_segmentation tests.test_mediapipe_landmarks
```

Neun neue automatisierte Tests prüfen Farbneutralität, lokale Helligkeit und
Textur, unveränderte Pixel außerhalb harter/weicher Masken, Iris-Seite,
Pupillen-/Reflex-/Lidschutz, ungültige Werte, Maskenimport, echtes HTTP,
Ergebnisexport, Übernahme/Reset und veraltete Arbeitsbildrevisionen.
Die bisherigen Segmentierungs-, Landmarken-, Browser- und Dialogtests wurden
ebenfalls ausgeführt: 98 bestehende Tests bestanden. Das ist keine Messung der
visuellen Qualität eines generativen Bildmodells.

Zusätzlich wurde der Ein-Gesichtmodus des Segmentierers mit null, einem und
zwei Gesichtern geprüft. Ein echter Headless-Edge-Lauf auf `05333.png` verwendete
MediaPipe für die bildrechte Iris sowie FaRL für Haare und Haut. Die Irisänderung
betraf 1.387 Pixel, außerhalb der Maske blieb alles exakt unverändert. Drei
Bildansichten, ZIP-Download, zweiter Farbtest nach Übernahme, Reset und mobile
Darstellung funktionierten ohne JavaScript-Fehler. Temporäre Prüfskripte und
Screenshots bleiben im Cache; Playwright ist keine Anwendungsabhängigkeit.

Die Anwendung bietet Farbkorrektur und Maskenbearbeitung. Bartfarbe kann auf
automatischen oder handgezeichneten Masken geändert werden. Bartentfernung und
neue Frisuren lassen sich im darauf aufbauenden Inpainting-Branch über Colab
testen; siehe [Inpainting-Anleitung](INPAINTING.md).
