# Automatische Bart- und Schnurrbartmasken

Vorhandene Barthaare werden mit einem separaten Segmentierungsmodell erkannt.
Der Schnurrbartbereich wird anhand zusammenhängender erkannter Haarflächen und
der Gesichtslandmarken ausgewählt. Die Segmentierung läuft lokal ohne Sprachmodell.

Für bartlose Haut erstellt **Fläche zum Hinzufügen erstellen** einen geometrischen
Vorschlag aus MediaPipe-Landmarken. Dieser Modus erkennt keine vorhandenen Haare.
Die Fläche ist zwischen 75 und 150 Prozent skalierbar; eine zusätzliche Randzugabe
von 0–20 Bildpixeln ist möglich. Lippen bleiben geschützt. Vorschläge vor der
Verwendung prüfen und gegebenenfalls mit Pinsel und Radierer korrigieren.

## Modellwahl und Begründung

Verwendet wird der veröffentlichte **YOLOv8l-Segmentierungscheckpoint** aus
[prashants975/Beard-Hair-Image-Segmentation](https://github.com/prashants975/Beard-Hair-Image-Segmentation).
Das Projekt enthält tatsächlich herunterladbare Gewichte und einen
[Klassensatz mit `beard` und `hair`](https://github.com/prashants975/Beard-Hair-Image-Segmentation/blob/510f0ca6c66d42a1c52add09669fd36ee1e65af0/dataset/data.yaml).
Das Trainingsnotebook verwendet `yolov8l-seg.pt`; der veröffentlichte Checkpoint
heißt `best_hair_117_epoch_v4.pt`. Der Name allein ist irreführend: Die geladenen
Modellmetadaten bestätigen `{0: 'beard', 1: 'hair'}`. Wir übernehmen ausschließlich
die Bartklasse. Instanzmasken sind echte Modellvorhersagen, keine Gesichtspolygone.
Die [Ultralytics-Dokumentation](https://docs.ultralytics.com/tasks/segment/)
beschreibt die Ausgabe aus Klassen, Konfidenzen und Pixelmasken.

Unser vorhandenes FaRL/CelebM-Modell besitzt keine Bartklasse. Seine Kopfhaarmaske
als Bartmaske zu verwenden wäre fachlich falsch. Ein reiner Bart-/Kein-Bart-
Klassifikator liefert ebenfalls keine Pixelmaske. Mehrere recherchierte
Bartprojekte veröffentlichen nur Beschreibungen oder benötigen eigenes Training;
hier ist ein sofort lokal prüfbarer Checkpoint der entscheidende Vorteil.
Es wird **kein eigenes Modell trainiert**.

Reproduzierbare Modellquelle:

- Repository-Revision: `510f0ca6c66d42a1c52add09669fd36ee1e65af0`.
- Gewichte: `models/best_hair_117_epoch_v4.pt`, 92.276.690 Bytes.
- SHA-256: `6cc66194fe2ab067cced94f9831ea4ac93961d8323ce541193d4eb0aaf9e2e6a`.
- Lokal: `.cache/beard-segmentation/beard-hair-yolov8l.pt`.
- Bibliothek: `ultralytics==8.3.235`; CPU, Eingabeauflösung 640,
  `retina_masks=True` für Masken in Originalgröße, Bartklasse 0,
  Standard-Konfidenzschwelle 0,25.

Der erste Aufruf lädt die feste Datei über HTTPS, prüft Größe und Prüfsumme und
verschiebt sie erst nach erfolgreicher Prüfung an den Zielpfad. Ein vorhandener
abweichender Checkpoint wird abgewiesen. Das ist besonders für PyTorch-
Checkpoints wichtig, deren Ladevorgang Python-Objekte rekonstruieren kann.
Keine frei wählbaren fremden Checkpoints und keine automatische Paketinstallation
während einer Bildbearbeitung. Gewichte und Laufzeitkonfiguration bleiben im Cache.

Das Quellenrepository enthält eine [MIT-Lizenz](https://github.com/prashants975/Beard-Hair-Image-Segmentation/blob/510f0ca6c66d42a1c52add09669fd36ee1e65af0/LICENSE).
Die verwendete Ultralytics-Bibliothek steht unter
[AGPL-3.0](https://github.com/ultralytics/ultralytics/blob/v8.3.235/LICENSE).
Die Repository-Lizenz allein bedeutet daher keine pauschal permissive Lizenz
für den gesamten Modell- und Bibliotheksstack. Gewichte werden nicht ins Git
aufgenommen. Für eine spätere Veröffentlichung diese Bedingungen berücksichtigen.

## Ausprobieren

Die optionale Bibliothek wurde in der aktuellen Projektumgebung installiert.
Für eine weitere Installation, ohne die übrige Umgebung neu zu synchronisieren:

```powershell
uv pip install --python .venv/Scripts/python.exe -r src/appearance/requirements-beard.txt
```

Alternativ ist die Abhängigkeit als Projekt-Extra `beard-segmentation` samt
`uv.lock` hinterlegt. MediaPipe muss wie bei der Iris verfügbar sein:
`python -m src.landmarks.setup`. Die isolierte Landmarkenumgebung wird wiederverwendet.
Die Gewichte wurden für unsere Tests bereits heruntergeladen. Auf einem anderen
Rechner erfolgt der Download beim ersten automatischen Bartauftrag. Optional vorab:

```powershell
.venv/Scripts/python.exe -m src.appearance.beard
```

1. Laufenden Appearance-Server mit `Strg+C` beenden und neu starten:
   `.venv/Scripts/python.exe -m src.appearance`.
2. `http://127.0.0.1:8766` aufrufen; bei bereits offener Seite `Strg+F5`.
3. Bild auswählen, **Bart / Schnurrbart** wählen. Zunächst **Gesamter Bart inkl.
   Schnurrbart** verwenden und **Maske automatisch bestimmen** drücken.
4. Roten Bereich prüfen, nötigenfalls zeichnen oder radieren. Lippen werden
   geometrisch ausgespart. Ein Masken-Download ist nicht nötig.
5. Direkt Farbe anwenden oder unten **Bart entfernen** auswählen und ein
   Colab-Testpaket erstellen. Achtung: Ein Aufgabenwechsel leert wie bisher die
   Maske; die gewünschte Inpainting-Aufgabe am besten vor der Erkennung wählen.
   Das Testpaket enthält die tatsächlich angezeigte/korrigierte Maske.

Für einen neuen Bart auf einem bartlosen Gesicht **Fläche zum Hinzufügen
erstellen** wählen oder zeichnen. Ein Segmentierer erkennt vorhandene Bildinhalte;
der zusätzliche Flächengenerator schlägt eine Bearbeitungsregion anhand der
Gesichtslandmarken vor. Das Bild selbst wird dabei noch nicht verändert.

## Was Modell und Geometrie jeweils machen

`beard.py` lädt das Modell erst auf Anforderung und hält es für weitere Bilder
bereit. `MaskProvider` lädt dafür kein FaRL und kein LLM. MediaPipe prüft zuerst,
dass genau ein Gesicht erkannt wurde. Bartinstanzen müssen dieses Gesicht
überlappen; Kopfhaar-Instanzen werden ausgeschlossen.

Das Modell hat **keine eigenständigen Klassen für Schnurrbart, Wangenbart,
Kinnbart oder Stoppeln**. Es erkennt eine gemeinsame Bartklasse. Die Auswahl
**Nur Schnurrbart** sucht jetzt Modellpixel über der zentralen Oberlippe und
folgt von dort zusammenhängenden Modellpixeln bis zu den Spitzen. Eine weite,
weich begrenzte ovale Umgebung begrenzt das Wachstum in einen verbundenen Vollbart.
Mundbreite und Kopfneigung kommen aus MediaPipe. **Bart ohne Schnurrbart** entfernt
die so ausgewählte Fläche. Diese Unterscheidung ist räumliche Nachbearbeitung,
kein separat erlerntes Modell. Ohne Randzugabe fügt sie keine Pixel hinzu.
Fehlende Modellpixel, vom Zentrum getrennte Spitzen oder verbundene Vollbärte
können weiterhin manuelle Korrekturen erfordern.

Das äußere Lippenpolygon wird ausgespart. Weiche Ränder entstehen nur innerhalb
der erkannten Fläche. Standardmäßig ist **Randzugabe** 0; nur ein bewusst
gewählter Wert erweitert die Fläche um bis zu 20 Bildpixel. Der Lippenschutz
wird anschließend erneut angewendet. Für vollständige Entfernung einzelner
Randhaare oder Stoppelschatten kann weitere manuelle Korrektur erforderlich sein.

Die **Erkennungsschwelle** 0,10–0,90 ist eine Objekt-Konfidenzschwelle, keine
pixelweise Genauigkeitsangabe und kein Konturregler. Höher bedeutet, dass unsichere
Instanzen ganz verworfen werden können. Die Kontur wird dadurch nicht automatisch
schmaler. 0,25 ist der getestete Ausgangswert.

Keine Erkennung, ungültige Parameter, null/mehrere Gesichter oder fehlende
Abhängigkeiten ergeben eine sichtbare Fehlermeldung. Die Oberfläche leert vor
einem neuen Erkennungsversuch ihre alte Maske, sodass nach einer fehlgeschlagenen
Erkennung kein alter Bereich versehentlich angewendet wird. Es gibt keine
erfundene Ersatzmaske. Manuelles Zeichnen/Importieren bleibt möglich.

## Einbindung und Nachvollziehbarkeit

- `beard.py`: gepinnte Gewichte, Downloadprüfung, CPU-Inferenz, Teilbereiche und
  Lippenschutz. Modellinferenz erfolgt über die bestehende serielle Job-Warteschlange.
- `masks.py`: zusätzliche, lazy geladene Bartquelle hinter `MaskProvider.generate`.
- `service.py`: reicht Bereich und Erkennungsschwelle an die Quelle weiter.
- Browser: automatische Bartmaske, Teilbereich, Schwelle und JSON-Metadaten.
  Metadaten sind unter **Verwendete Maske und Parameter** nach der Erkennung sichtbar;
  nach Farbaufträgen stehen sie in `request.json` unter `mask_origin`.
- Konfidenzen, Modellrevision, Gewichts-Hash, Landmarkenmodell und Pixelzahl werden
  protokolliert. Manuelle Maskenänderungen werden bei Farbaufträgen erkannt.
  Das unveränderte Colab-Paketformat überträgt Bild, endgültige Maske und deren
  Hash; es überträgt bisher keine zusätzliche Segmentierer-Provenienz.
- Die Maske bleibt ein `gray8`-Bytearray. Canvas dient nur zur Vorschau.
  Download, Farbkorrektur und Inpainting verwenden dieselben Maskenwerte.
- Das Colab-Notebook wurde aus den aktualisierten Quellen neu erstellt. Es lädt
  für die bestehende SDXL-Paketbearbeitung weiterhin keinen Bartsegmentierer.

## Prüfungen und beobachtete Grenzen

```powershell
.venv/Scripts/python.exe -m unittest tests.test_beard_segmentation tests.test_appearance tests.test_appearance_inpainting
```

25 Tests bestanden: sieben neue Barttests plus 18 bestehende Appearance-/
Inpainting-Tests. Geprüft werden unter anderem Klassenisolation, keine erfundene
Maske bei fehlender Erkennung, Erkennungsschwelle, Originalgröße, Lippen-/
Wangenschutz, atomarer/validierter Download, ungültige Landmarken, Modellreuse,
Mehrgesicht-Abbruch, Farbauftrag und echter Inpainting-Paketexport. Die neuen
automatisierten Tests ersetzen die Modellinferenz gezielt durch kontrollierte
Ausgaben; die folgenden Bildtests verwendeten die echten Gewichte.

Weitere 17 bestehende Segmentierungs- und MediaPipe-Tests bestanden ebenfalls
(`tests.test_segmentation`, `tests.test_mediapipe_landmarks`). `tests/__init__.py`
verhindert dabei die Namenskollision mit einem mitinstallierten fremden
`tests`-Paket; die dokumentierten Modulaufrufe bleiben ausführbar.

Echte lokale CPU-Proben mit den vom Nutzer bereitgestellten Bildern:

| Bild | Beobachtung bei Schwelle 0,25 |
| --- | --- |
| `data/moustache_removal.zip`, `image.png` | Schnurrbart erkannt, Modellkonfidenz ca. 0,833; vollständige Maske nach Lippenschutz 18.275 Pixel. |
| `data/bundle_bearded_girl.zip`, `result.png` | Generierter Kinn-/Wangenbart erkannt, ca. 0,733; vollständige Maske 48.455 Pixel. |
| `data/add_brown_hair_girl.zip`, `image.png` | Keine Bartinstanz; verständliche Ablehnung statt Gesichtsmaske. |

Die reine YOLO-Inferenz dauerte bei 1024×1024 etwa 3–5 Sekunden; der gesamte
Maskenpfad inklusive isoliertem MediaPipe-Unterprozess bei warmem Modell etwa
5–7 Sekunden, beim ersten Aufruf rund 18 Sekunden. Downloadzeit kommt auf einem
neuen Rechner hinzu. Das sind Messungen dieses Rechners, keine Echtzeitgarantie.

Ein echter Headless-Edge-Lauf mit denselben Gewichten prüfte sechs automatische
Maskenaufträge: gesamter Schnurrbart, Schnurrbart-Teilbereich, gesamter Kinn-/
Wangenbart, Bart ohne Schnurrbart sowie korrekte Ablehnung bei fehlendem
Schnurrbart und bartlosem Gesicht. Die gesamte Browser-Wartezeit betrug warm
etwa 5–11 Sekunden; der erste Auftrag dauerte 14 Sekunden. Beim Farbauftrag
änderten sich 18.275 Pixel, außerhalb der Maske blieb alles exakt identisch und
das Arbeitsbild wurde nicht automatisch überschrieben. Graustufen-PNG-Download
und ein anschließend vom echten Paketloader validierter SDXL-Export funktionierten.
Canvas-Auslesen und Canvas-Export waren während des Tests absichtlich blockiert;
keine JavaScript-Fehler. Diese Prüfung erzeugte kein neues SDXL-Bild.

Historischer Stand vom 29. November: Eine erste zu breite Schnurrbartbegrenzung markierte fälschlich seitlichen
Wangenbart. Daraufhin wurde sie enger oberhalb der Oberlippe gestaltet und ein
Regressionstest ergänzt. Das Bild mit Kinn-/Wangenbart ohne Schnurrbart liefert
nun bei „Nur Schnurrbart“ keine Maske. Die konservative Begrenzung kürzt am
Schnurrbartbild allerdings die seitlichen Spitzen; „Gesamter Bart“ behält sie.

Diese drei Bilder sind ein Funktionstest, kein Qualitätsbenchmark. Insbesondere
helle/graue, sehr dünne oder sehr lange Bärte, Stoppeln, Profilansichten und
schwierige Beleuchtung müssen noch manuell geprüft werden. Zwei Vergleichsbilder
sind dasselbe Gesicht, einmal mit synthetisch erzeugtem Bart. Daher lässt sich
daraus keine belastbare Aussage über verschiedene Hauttöne, Altersgruppen oder
die allgemeine Segmentierungsqualität ableiten.

Temporäre Bildproben, Masken und Messwerte liegen unter
`.cache/beard-segmentation/`; Browser-Prüfskripte unter `.cache/browser-check/`.
Die Original-ZIPs wurden nur gelesen und nicht verändert.
