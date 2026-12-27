# Bart- und Frisurtests ohne Sprachmodell

**Ergänzung vom 6. Dezember:** [Rohbild und Maskenüberblendung vergleichen](../experimental_lab/DIAGNOSTIK_2026-12-06.md).
Vorbereitung Version 4 speichert die tatsächlichen Modelleingaben, das native
Modellbild und den ausgerichteten Vorschlag vor der Überblendung. Beide SDXL-
Notebooks aktualisieren; ältere Ergebnisse bleiben ohne erfundene Rohbilder nutzbar.

**Ergänzung vom 4. Dezember:** Die neue
[Experimentierwerkstatt](../experimental_lab/README.md) bietet drei Seeds pro
Auftrag mit Kandidatenauswahl. Das aktualisierte manuelle Notebook akzeptiert
neben Einzelpaketen auch `seed-requests.zip` und gibt `seed-results.zip` zurück.
Eine Pipeline verarbeitet die Varianten nacheinander; Bild und Maske bleiben
für alle drei identisch. Neue Brillen-/Hut-/Narbenversuche bleiben experimentell.

Stand: 28. November 2026. Branch `feature/appearance-inpainting`, aufbauend auf
`feature/appearance-colors`. Beide basieren auf `ui`; `main` bleibt unverändert.
Der Inpainting-Branch enthält auch die vollständige Farboberfläche.

**Direkter Browserweg:** Für Tests ohne manuellen ZIP-Transfer den neuen
GPU-Dienst mit `appearance_gpu_service.ipynb` verbinden und **Bearbeitung starten**
verwenden. [Schrittweise Einrichtung, Architektur und Grenzen](DIRECT_GPU.md).
Der folgende Ablauf bleibt als manueller Alternativweg erhalten.

Update vom 30. November: automatische Bearbeitungsflächen auch auf bartloser
Haut und ein eigenes Preset **Schnurrbart hinzufügen**. Dafür das aktuelle
Notebook herunterladen; ältere eingebettete Paketloader kennen dieses Preset
noch nicht. [Ursache, Umsetzung und Tests](BEARD_MASKS_UPDATE_2026-11-30.md).

## Ziel und Ablauf

Farbkorrektur kann keine Bartpixel durch Haut ersetzen und keine neue Frisur
erzeugen. Dafür wird ein getrenntes generatives Backend ergänzt. Zunächst wird
die manuelle Bildbearbeitung geprüft, bevor ein LLM diese Aufträge erzeugt.

1. Lokal `.venv/Scripts/python.exe -m src.appearance` starten.
2. Bild auswählen. Unter **Bart und Frisur in Colab testen** die Aufgabe wählen.
   Die Auswahl wechselt auf Bart beziehungsweise Haare und leert die alte Maske.
3. Vorhandenen Bart automatisch bestimmen lassen (Bereich **Bart / Schnurrbart**;
   [Modell und Einrichtung](BEARD_SEGMENTATION.md)) oder mit dem Pinsel markieren.
   Beim Hinzufügen eines neuen Bartes oder Schnurrbartes wird **Fläche zum
   Hinzufügen erstellen** vorausgewählt. Oben auf **Bearbeitungsfläche erstellen**
   klicken, Größe prüfen und bei Bedarf zeichnen oder radieren.
   Bei Haaren zunächst FaRL verwenden und
   korrigieren. Mund, Lippen und gewünschte Kieferkontur sorgfältig aussparen.
   Für neue/längere Haare auch die neue Zielfläche markieren. Für kürzere Haare
   die zu entfernenden Haare einschließen, damit Hintergrund entstehen kann.
4. Die englische Bildbeschreibung anpassen; sie geht direkt an den Textencoder
   des Bildmodells, ohne LLM-Übersetzung. Presets: Bart entfernen, Bart hinzufügen,
   Schnurrbart hinzufügen, Frisur ändern, eigene Beschreibung.
5. **Testpaket für Colab erstellen** lädt `request.zip` herunter. Der lokale
   Rechner lädt dabei kein Bildmodell. Das Paket enthält das aktuelle Arbeitsbild,
   die tatsächliche Pinselmaske und einen validierten Auftrag mit Pixel-Hashes.
6. Das Notebook über den Button herunterladen oder
   [`appearance_inpainting.ipynb`](../../notebooks/appearance/appearance_inpainting.ipynb)
   in Colab öffnen. Eine separate GPU-Laufzeit verwenden, ohne geladenes Qwen.
7. Zellen nacheinander ausführen und das Testpaket hochladen. SDXL lädt einmal.
   Für weitere Versuche die Upload- und Bearbeitungszellen erneut ausführen;
   die bestehende Pipeline wird wiederverwendet.
8. Die heruntergeladene `bundle.zip` über **Ergebnis-ZIP aus Colab importieren**
   laden. Danach stehen Original, Ergebnis, Differenz, Messwerte und Downloads
   nebeneinander zur Verfügung. **Ergebnis als Arbeitsbild übernehmen** erlaubt
   den nächsten manuellen Schritt, etwa eine Farbkorrektur.

Die Pakete enthalten Bilddaten. Der Upload nach Colab geschieht ausdrücklich
durch die Dateiauswahl. Kein API-Key, Tunnel, Drive-Mount oder LLM notwendig.
Colab-Nutzungsgrenzen und die jeweilige GPU-Ausstattung gelten weiterhin.

## Modellwahl und technische Grenzen

Erster Kandidat ist
[`diffusers/stable-diffusion-xl-1.0-inpainting-0.1`](https://huggingface.co/diffusers/stable-diffusion-xl-1.0-inpainting-0.1).
Das Modell nimmt Bild, Maske und Text entgegen. Der vorhandene FLUX-Code bleibt
unverändert; SDXL bietet einen getrennten ersten Vergleich ohne die gleichzeitige
Speicherlast des Qwen-Sprachmodells. Diese Auswahl ist ein Testkandidat und keine
Behauptung, dass SDXL Bartentfernung oder Identität bereits zuverlässig beherrscht.

Die Pipeline verwendet FP16-Gewichte, CPU-Offloading und VAE-Tiling. Diese
[Diffusers-Speicheroptionen](https://huggingface.co/docs/diffusers/optimization/memory)
verringern GPU-Speicherbedarf, können aber Zeit kosten. Das Notebook installiert
Diffusers `>=0.35,<0.37`, Transformers `>=4.44,<5`, Accelerate `>=1,<2` und
übliche Bildabhängigkeiten. Der bestehende Colab-PyTorch bleibt erhalten.
Die tatsächlich verwendeten Bibliotheksversionen werden im Ergebnis protokolliert.
Der Modellname wird gespeichert; eine unveränderliche Modellrevision ist hier
noch nicht festgeschrieben. Ein Seed ist kein Versprechen geräteübergreifend
identischer Pixel.

Die maximale Inferenzseite kann 512, 768 oder 1024 Pixel betragen. Das
Seitenverhältnis bleibt erhalten, kleinere Bilder werden nicht hochskaliert.
Die Eingabe wird auf Vielfache von 64 gepolstert und anschließend zurückgeführt.
Das Ergebnis wird nur innerhalb der ursprünglichen, eventuell weichen Maske
übernommen. Außerhalb bleibt das Arbeitsbild exakt erhalten; der Import prüft
diese Eigenschaft erneut und berechnet die Differenz selbst.

Eine große oder ungenaue Maske kann innerhalb ihres Bereichs Lippen, Kiefer
oder andere Merkmale ändern. Bartentfernung erzeugt plausible Haut, nicht die
tatsächlich verdeckte Haut. Deshalb Original und Ergebnis an verschiedenen
Gesichtern beurteilen. Negative Prompts sind keine Garantie für Ähnlichkeit.
Die mitgelieferten Presets sind Ausgangspunkte, keine nachgewiesenen optimalen
Formulierungen. Auf echte Modelltests folgen erst deren Optimierung und weitere
Modellvergleiche.

## Dateien, Import und spätere Integration

- `packages.py`: validiertes ZIP-Format, Operationszuordnung, Parametergrenzen
  und Bild-/Maskenbindung. Fremde Dateinamen werden nicht auf die Platte entpackt.
- `inpainting.py`: lazy geladene `SdxlInpainter`-Pipeline, Vorbereitung,
  Inferenz, Compositing und gemeinsame Ergebnisartefakte.
- `prepare_colab.py`: reproduzierbarer Notebook-Codebundle mit Hash; ohne Bilder,
  Zugangsdaten oder Gewichte. Das Notebook lässt sich unabhängig vom Checkout
  verwenden. Nach Codeänderungen neu erzeugen.
- Browser-Export unter `.cache/appearance/<Bild-ID>/runs/<Export-ID>/request.zip`.
- Lokale Inferenz unter `.cache/appearance_inpainting/<Lauf-ID>/`; in Colab unter
  `/content/appearance_results/<Lauf-ID>/`. Das Notebook zeigt den Vergleich und
  lädt die ZIP herunter. Änderungen in Colab gehen bei Laufzeitende verloren,
  sofern sie nicht heruntergeladen wurden.
- Rückimport nur zum identischen aktuellen Arbeitsbild. Nach dessen Übernahme
  oder Reset kann ein älteres Paket abgewiesen werden. Ergebnis-ZIPs bis 20 MB;
  bei größeren Dateien Bild vor dem Export verkleinern. PNG-Masken müssen exakt
  zum Bild passen, Schwarz bedeutet Schutz, Weiß Bearbeitung.

Später kann ein LLM denselben validierten Auftrag erzeugen: `backend`, `region`,
`operation` und Parameter bestimmen das Bearbeitungsmodul. Das heutige Warping-
JSON wird dafür nicht still umgedeutet. Die tatsächliche Ausführung und der
Pixelschutz bleiben Aufgaben der Anwendung. Der manuelle Weg bleibt als
Referenz und zum unabhängigen Prüfen des Sprachverständnisses verfügbar.

## Tests und ehrlicher Prüfstand

```powershell
.venv/Scripts/python.exe -m unittest tests.test_appearance tests.test_appearance_inpainting tests.test_segmentation tests.test_mediapipe_landmarks
.venv/Scripts/python.exe -m src.appearance.prepare_colab
```

**115 Tests bestanden im gemeinsamen Gesamtlauf:** 16 neue Farb-/Inpainting-Tests,
die neue Prüfung des Ein-Gesichtmodus und 98 Bestandsprüfungen. Die sieben
Inpainting-Tests prüfen Pakete, Grenzen, Manipulation der Bildbindung,
Maskenbindung, Padding, Pipeline-Wiederverwendung, Seed-Übergabe, Import eines
Ergebnisses, Abweisen fremder Bilder und unzulässiger Änderungen außerhalb der
Maske sowie Notebook-Syntax. Die teure Modellinferenz ist dabei ersetzt.

Ein zweiter echter Headless-Edge-Lauf prüfte Notebook-Download, abgewiesene leere
Maske, Zeichnen mit dem Pinsel, Export-Download, Rückimport und alle drei
Bildansichten ohne JavaScript-Fehler. Nur die Bildgenerierung war ersetzt.
MediaPipe, FaRL, Iris-Farbänderung und ZIP-Download wurden bereits im Farbzweig
mit echten Modellen auf `05333.png` geprüft.

**Kein echter SDXL-GPU-Lauf wurde hier ausgeführt.** Das Colab-Notebook ist für
diesen nächsten manuellen Test vorbereitet. Es gibt noch keine belastbare
Qualitätsaussage zu Bart, Frisur, Ähnlichkeit oder Laufzeit auf einer T4.

Optional auf einem Rechner mit eigener CUDA-GPU:

```powershell
.venv/Scripts/python.exe -m src.appearance.inpainting --request request.zip
```

Ohne CUDA wird verständlich auf Colab verwiesen. Ein expliziter `--device cpu`
ist für technische Versuche möglich, kann jedoch sehr langsam sein. Der
Modellaufbau erfolgt erst nach erfolgreicher Paketvalidierung.
