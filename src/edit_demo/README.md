# Interaktiver Colab-Prototyp: Text bis zum bearbeiteten Bild

Stand: 23. November 2026. Einstieg:
[interactive_edit.ipynb](../../notebooks/edit_demo/interactive_edit.ipynb).

Ein Bild auswählen, eine einzelne Änderung beschreiben und das Ergebnis direkt
neben dem Original sehen. Qwen3-14B bleibt zwischen Anfragen geladen; der bisherige
manuelle JSON-Transfer entfällt. Modellinferenz, Landmarkenerkennung und Warping
laufen für diesen Prototyp in derselben Colab-Sitzung. Das ausgewählte Bild wird
also bewusst in Colab hochgeladen und dort verarbeitet.

## Start in Colab

1. [Google Colab](https://colab.research.google.com/) öffnen und das Notebook
   `notebooks/edit_demo/interactive_edit.ipynb` über **Datei → Notebook hochladen**
   auswählen. Das Notebook enthält den benötigten Projektcode bereits.
2. Unter **Laufzeit → Laufzeittyp ändern** eine GPU wählen. Ziel ist eine
   T4 mit nominell 16 GB VRAM oder größer. Eine frische Laufzeit verwenden,
   in der keine anderen großen Modelle geladen sind.
3. **Laufzeit → Alle ausführen** wählen. Abhängigkeiten und das kleine
   MediaPipe-Modell werden eingerichtet, dann Qwen3-14B geladen. Der erste
   Qwen-Download umfasst ungefähr 30 GB und benötigt Zeit. Der bekannte
   Einzelvergleich benötigte rund 13 Minuten für Laden inklusive möglicher
   Downloads; das ist keine feste Dauer für diese Demo.
4. Der native Colab-Dateiupload erscheint vor der Oberfläche. Dort genau ein
   PNG/JPEG/WebP mit einem gut sichtbaren Gesicht wählen und die Übertragung
   abwarten. Erst danach erscheint die Oberfläche mit Vorschau und aktivem Button.
5. Einen Wunsch eingeben, beispielsweise „Nase leicht schmaler“,
   „Oberlippe deutlich dünner“ oder „Das rechte Auge mittel größer“, dann
   **Änderung anwenden** drücken. Für weitere Wünsche nur dieses Eingabefeld
   und den Button verwenden, nicht erneut das gesamte Notebook ausführen.
6. Mit **Ergebnis herunterladen** das letzte erfolgreiche Ergebnis als ZIP sichern.

Es sind keine API-Schlüssel, Google-Drive-Freigaben oder zusätzlichen ZIP-Uploads
nötig. Es wird kein öffentlicher Server gestartet und kein Tunnel geöffnet.
Die Widgets arbeiten direkt im Notebook. Colab-Ressourcen und Sitzungsdauer
sind begrenzt; Ergebnisse rechtzeitig herunterladen.

Ein bereits vorhandenes passendes `engine`-Objekt aus dem bisherigen 14B-Notebook
kann in derselben Sitzung weiterverwendet werden. Dafür müssen die Setup-,
Paket- und Modellladezellen der Demo in dieser Sitzung ausgeführt werden.
Die Ladezelle prüft Modellname/Revision und verwendet dann die vorhandenen
Gewichte. Wenn andere Projektmodule oder inkompatible Pakete schon geladen
sind, ist eine frische Sitzung die verlässlichere Variante. Ein neuer
Modelldownload ist nicht bei jeder Anfrage nötig.

## Bedienung und aktueller Umfang

- Automatisch unterstützt: Nase, Augen, Augenbrauen, Lippen, Oberlippe,
  Unterlippe und Mund. Die übrigen Warping-Bereiche benötigen derzeit manuelle
  Annotationen und sind in dieser Upload-Demo nicht verfügbar.
- Links/rechts meint standardmäßig die **Bildansicht**, entsprechend der
  getroffenen Produktentscheidung. Ausdrücklich anatomische Seiten werden
  nicht still als Bildseiten interpretiert.
- Jede Änderung wird auf das **hochgeladene Original** angewendet. Mehrere
  Wünsche nacheinander sind unabhängige Bearbeitungen. Das verhindert eine
  unbemerkte Akkumulation beim Vergleichen von leicht/mittel/stark.
- Eine Rückfrage oder Nichtänderung erzeugt kein neues Bild. Das letzte
  erfolgreiche Ergebnis bleibt sichtbar; die Meldung sagt ausdrücklich,
  dass nichts geändert wurde. Mehrstufiger Dialogzustand wird später ergänzt.
- Während der Verarbeitung sind Upload und Eingabe gesperrt. Doppelklicks
  starten keine parallelen LLM-Anfragen. Die aufwendige Verarbeitung läuft in
  einem Hintergrundthread, damit die Notebook-Oberfläche reagieren kann.
- Unter **Verstandene Anweisung und Laufzeiten** sind Entscheidung und Zeiten
  bei Bedarf einsehbar. Fehlgeschlagene Aufrufe werden mit einer Meldung angezeigt.
  Während einer Anfrage zeigt die Oberfläche die aktuelle Phase mit vergangener
  Zeit: Textverständnis, Prüfung, Vorbereitung/Erkennung der Gesichtsmerkmale
  oder Bildbearbeitung und Speichern. Die Zeiten für Landmarken und Warping
  werden nach Abschluss zusätzlich getrennt ausgegeben. Das unterscheidet die
  gemessene reine LLM-Antwortzeit vom gesamten Ablauf.

Wird nur die Oberflächenzelle neu ausgeführt, schließt sie die alte Oberfläche
und öffnet den nativen Dateiupload erneut. Das LLM bleibt geladen. Ein Neustart der
Oberfläche während einer laufenden Änderung wird abgelehnt.

## Ergebnisdateien

Der Download enthält `result.png`, `original.png`, `comparison.png`, `edit.json`,
`run.json`, `instruction.json` und `llm_request.json`. Die Anweisung, Zahlenwerte,
Modellherkunft, Demo-Promptversion und der Quellpakethash bleiben nachvollziehbar.

In Colab liegen die Dateien unter:

```text
composite_edit_demo/<Quellpakethash>/workspace/
  images/<Bildkennung>/original.png
  images/<Bildkennung>/landmarks.json
  images/<Bildkennung>/<Merkmal>.json
  results/<UTC-Zeitstempel>/original/
```

Die Originalbilder werden nicht überschrieben. Landmarken werden einmal pro
hochgeladenem Bild ermittelt und für die weiteren unabhängigen Wünsche
wiederverwendet. Bei einem neuen Bild wird dieser Cache zurückgesetzt.
Die ZIP-Datei sichert das letzte erfolgreiche Ergebnis; eine anschließende
Rückfrage löscht dieses Ergebnis nicht.

## Warum ein eigener Ordner unter `src/`?

`src/edit_demo` verbindet die vorhandenen Komponenten und stellt eine Oberfläche
bereit. Es ist deshalb kein weiterer LLM-Interpreter und gehört nicht in die
Modelllogik selbst:

| Modul | Verantwortung |
| --- | --- |
| `src/edit_demo/session.py` | Bildauswahl, Wiederverwendung von Modell/Landmarken, validierter Aufruf, Ergebnisarchiv |
| `src/edit_demo/notebook_ui.py` | Notebook-Widgets, asynchrone Bedienung, Bildanzeige und Download |
| `src/edit_demo/prepare_colab.py` | Eigenständiges Notebook samt geprüftem Quellpaket erzeugen |
| `src/llm_edit/colab_runtime.py` | Bereits getestete Qwen3-14B-Inferenz, unverändert wiederverwendet |
| `src/llm_edit/catalog.py` und `runner.py` | Validierung/Zuordnung zu Zahlenwerten und vorhandene Warping-Ausführung |
| `src/landmarks` | Vorhandene CPU-MediaPipe-Erkennung und geometrische Adapter |
| `src/warping` | Bestehende Bildverformung und geometrische Grenzen |

Die Session erhält das Modellobjekt als Abhängigkeit. Ein späteres anderes
GPU-Backend kann dieselbe Schnittstelle liefern, ohne die Bildverformung oder
die Oberfläche neu zu implementieren. Es wurde kein zweiter Warping-Algorithmus
und keine neue Wortliste zur Interpretation der Wünsche geschrieben.

## Prompt, Intensitäten und Quellenpaket

Die Demo verwendet eine eigene Promptversion `edit-demo-v1-image-sides`:
rechts/links bedeutet die Bildseite, und aktuell nicht automatisch ausführbare
Bereiche führen zu einer Nichtunterstützt-Meldung. Die Schema-Validierung und
der vollständige Reglerkatalog bleiben erhalten. Die eingefrorenen
`semantic-v1`-Benchmarks samt Sollwerten werden nicht verändert. Die alte
18/20-Quote ist daher keine bereits gemessene Erfolgsquote des Demo-Prompts.

Die aktuellen Größen-/Dickenfaktoren verwenden nominal ±8/16/24 Prozent.
Engere Reglergrenzen skalieren die Abstände proportional herunter. Die vorhandene
zusätzliche geometrische Begrenzung bleibt aktiv und wird gegebenenfalls in
der Bestätigung gemeldet. Eine größere Zahl garantiert nicht auf jedem Gesicht
denselben sichtbaren Effekt.

Das Notebook enthält nur die benötigten Python-Quellen und einen Prompt-/Schema-
Snapshot in einem eingebetteten ZIP. Bilder, Modellgewichte, Umgebungen und
Zugangsdaten werden nicht eingebettet. Ein Gesamthash und Einzeldateihashes
prüfen das entpackte Paket. Unterschiedliche Paketstände erhalten verschiedene
Arbeitsverzeichnisse. Projektmodule aus einem anderen bereits geladenen
Quellverzeichnis werden erkannt, damit keine alten Python-Imports verdeckt mit
neuen Dateien vermischt werden.

Die bisherigen LLM-Paketversionen bleiben festgelegt, hinzu kommen
`mediapipe==1.2.3` und `ipywidgets==8.1.8`. NumPy, Pillow und Matplotlib werden
über die Colab-Umgebung/Paketauflösung bereitgestellt. PyTorch/CUDA werden
wie beim erfolgreichen Vergleich aus der Colab-Laufzeit übernommen.
Es findet kein Training statt.

Notebook nach Codeänderungen neu erzeugen:

```powershell
.venv/Scripts/python.exe -m src.edit_demo.prepare_colab
```

## Tatsächlicher Prüfstand

**30 automatisierte Tests bestehen.** Die Demo-Prüfungen decken echte
Warping-Ausgaben aus der Session, Wiederverwendung von Modell und Landmarken,
Bezug aufs Original, Rückfragen ohne neue Bildausgabe, ungültige Antworten,
nicht verfügbare Bereiche, Quellpaket/Prompttrennung sowie asynchrone
Notebook-Bedienung mit Doppelklickschutz ab. Auch das Schließen einer alten
Oberfläche und das Verhindern eines Neustarts während der Verarbeitung werden
geprüft. Die GPU-Inferenz wird in diesen Tests kontrolliert ersetzt.

### Korrektur nach dem ersten Browserversuch

Im bereitgestellten Screenshot zeigte das FileUpload-Widget bereits „(1)“,
die Python-Oberfläche aber weiterhin „Bitte zuerst ein Bild hochladen“ und einen
deaktivierten Anwenden-Button. Die ausgewählte Datei war somit nicht erfolgreich
in die Bearbeitungssession übernommen worden. Die genaue Ursache der
Frontend-/Callback-Übertragung wurde aus dieser Umgebung nicht unabhängig
reproduziert.

Der Colab-Standardweg verwendet jetzt stattdessen `google.colab.files.upload()`
direkt in der ausführbaren Oberflächenzelle. Diese Funktion wartet auf die
Übertragung und liefert Dateinamen und Bytes an Python, bevor die Oberfläche
erzeugt wird. Der Upload hängt damit nicht mehr am FileUpload-Beobachter eines
ipywidgets-Widgets. Die Implementierung folgt dem
[Colab-eigenen Upload-Vertrag](https://github.com/googlecolab/colabtools/blob/main/google/colab/files.py).

Zusätzlich übernimmt die Oberfläche bereits geladene Bilder beim Start,
aktiviert den Button nach erfolgreicher Übernahme und versteckt leere
Bildflächen. Im optionalen Widget-Upload außerhalb dieses Colab-Standardwegs
werden auch Fehler beim Auspacken der Uploaddaten sichtbar gemeldet.
Callbacks ohne laufende asyncio-Schleife besitzen einen synchronen Rückfallweg.
Das Schließen ist wiederholbar, damit ein abgebrochener Upload erneut versucht
werden kann. Vier Regressionstests prüfen diese Übergänge einschließlich der
nativen Uploadzelle mit kontrolliert ersetztem Browserupload.

**Sofortreparatur für eine bereits laufende alte Sitzung**, ohne Modellneuladen:
in einer neuen Codezelle ausführen und das Bild dort erneut auswählen:

```python
from google.colab import files
from src.edit_demo.notebook_ui import preview_bytes

uploaded = files.upload()
if len(uploaded) != 1:
    raise ValueError('Bitte genau ein Bild auswählen.')
name, content = next(iter(uploaded.items()))
image = session.set_image(content, name)
editor.original_view.value = preview_bytes(image)
editor.original_view.layout.display = ''
editor.result_view.value = b''
editor.result_view.layout.display = 'none'
editor._message('Bild geladen. Du kannst jetzt die Änderung anwenden.')
editor._set_busy(False)
```

Diese Reparatur nutzt die bereits vorhandenen `session`-/`editor`-Objekte der
alten Sitzung und setzt weder das LLM noch dessen Gewichte zurück. Die
permanente Änderung ist im neu erzeugten Notebook enthalten. Der neue native
Browserupload muss weiterhin in Colab live geprüft werden; ein lokaler Test
mit simuliertem Upload ersetzt diese Browserprüfung nicht.

### Bei ungewöhnlich langer Verarbeitung

Eine Wartezeit über zwei Minuten wurde im ersten Browserversuch gemeldet.
Der bisherige 14B-Vergleich benötigte etwa fünf Sekunden **nur für die LLM-
Antwort**, nicht einschließlich erstmaligem MediaPipe-Import, Erkennung,
Warping und Bildspeichern. Aus einer pauschalen Verarbeitungsmeldung lässt sich
die Ursache nicht bestimmen. Die ergänzte Phasenanzeige macht diese Schritte
unterscheidbar; eine Beschleunigung oder die Ursache der gemeldeten langen
Wartezeit ist damit noch nicht nachgewiesen.

Ohne die Sitzung neu zu laden lässt sich die alte laufende Version mit dieser
Zelle untersuchen. Sie liest lediglich Bildgröße, Taskzustand und Aufrufstellen
des Verarbeitungsthreads; Bildinhalte und Modellgewichte werden nicht ausgegeben:

```python
import sys, traceback
print('Bildgröße:', session.original.size)
print('Task fertig:', editor.task.done() if editor.task else 'kein Task')
print('Landmarken vorhanden:', session._recipes is not None)
for frame in sys._current_frames().values():
    stack = traceback.extract_stack(frame)
    if any(s.name == 'apply' and s.filename.endswith('session.py') for s in stack):
        print('Verarbeitung:', [(s.filename.split('/')[-1], s.name, s.lineno) for s in stack[-8:]])
```

Die Ausgabe muss aus der betroffenen Colab-Sitzung kommen; aus der lokalen
Projektumgebung lässt sich der dort laufende Thread nicht beobachten. Ein
abgebrochener UI-Task beendet einen bereits laufenden Python-Hintergrundthread
nicht automatisch. Die neue Oberfläche gibt deshalb ihre Bedienelemente auch
bei einer Task-Unterbrechung erst frei, wenn die tatsächliche Verarbeitung
beendet ist.

Zusätzlich wurde die tatsächliche Notebook-Entpackzelle in einem neuen Python-
Prozess mit isoliertem Importpfad ausgeführt. Aus dem eingebetteten Quellpaket
liefen echte MediaPipe-Erkennung und drei Warping-Vorgänge für das vorhandene
Bild `05333.png`, mit gespeicherten tatsächlichen Qwen3-14B-Antworten für
Nasenbreite, Augengröße und Unterlippendicke. Alle drei änderten Bildpixel;
der Ergebnis-ZIP enthielt die erwarteten Artefakte. Die Modellladezelle wurde
mit einem vorhandenen Testobjekt ausgeführt und hat es wiederverwendet,
statt ein Modell nachzuladen. Die Ausgaben dieses Tests waren temporär.

**Noch nicht geprüft:** neuer vollständiger GPU-Lauf mit hochgeladenem Bild,
Demo-Prompt und Widget-Bedienung im Colab-Browser. Die bisherigen echten
Qwen3-14B-GPU-Ergebnisse stammen aus dem getrennten Modellvergleich. Die
lokalen Tests beweisen weder neue Sprachqualität noch die konkrete RAM-/VRAM-
Spitze des gesamten Colab-Ablaufs. Dieser letzte Live-Test erfolgt durch
Ausführen des fertigen Notebooks in Colab.

## Quellen

- [Qwen3-14B: Modell und nicht denkender Modus](https://huggingface.co/Qwen/Qwen3-14B)
- [Colab: interaktive Nutzung und Ressourcengrenzen](https://research.google.com/colaboratory/faq.html)
- [MediaPipe: Python-/Notebook-Einrichtung](https://developers.google.com/edge/mediapipe/solutions/setup_python)
- [Jupyter Widgets: Upload, Eingabe und Anzeige](https://ipywidgets.readthedocs.io/en/stable/examples/Widget%20List.html)
