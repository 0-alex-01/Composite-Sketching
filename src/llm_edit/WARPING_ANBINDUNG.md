# Qwen3-14B-Anweisung an lokales Warping übergeben

Stand: 23. November 2026.

Die Verbindung ist implementiert: **LLM-Ausgabe → lokale Validierung → begrenzte
Warping-Werte → Bildbearbeitung → Ergebnisdateien.** Das in Colab geladene
Qwen3-14B erzeugt die Anweisung. Das Bild und die Landmarken werden lokal
verarbeitet. Die Übergabe erfolgt derzeit über eine einzelne JSON-Datei;
eine dauerhaft verbundene Colab-Sitzung oder ein Netzwerkdienst ist nicht Teil
dieser Anbindung. Es sind keine numerischen Warping-Werte von Hand einzugeben.

## Benutzung

### 1. Wunsch in Colab eingeben und Anweisung exportieren

Im aktualisierten
[Notebook](../../notebooks/llm_edit/qwen3_14b_warping.ipynb) die Zelle
**„Eigene Änderung für lokales Warping exportieren“** verwenden:

```python
text = 'Nase etwas schmaler'
```

Die Zelle verwendet `engine.interpret(text)` des bereits geladenen Modells,
validiert die vollständige Antwort und lädt eine Datei wie
`warping_instruction_20261123T123456_123456Z.json` herunter. Auch eine Rückfrage
oder Nichtänderung lässt sich exportieren; beim lokalen Anwenden wird dann
kein Bild geöffnet oder bearbeitet. Eine abgebrochene/ungültige Antwort wird
nicht als ausführbare Anweisung exportiert.

Wenn das Modell in einer bestehenden Colab-Sitzung bereits geladen ist, die
genannte Exportzelle aus dem aktualisierten Notebook in die laufende Sitzung
kopieren und dort ausführen. Dafür sind weder ein neuer Modelldownload noch
ein weiterer Benchmark erforderlich. In einer frischen Sitzung zuerst die
Installations-, Snapshot- und Modellladezelle ausführen.

### 2. JSON lokal anwenden

Die heruntergeladene Datei beispielsweise als `.cache/warping_instruction.json`
ins Projekt legen und im Projektordner ausführen:

```powershell
.venv/Scripts/python.exe -m src.llm_edit --instruction .cache/warping_instruction.json --image data/segmentation_test/05333.png
```

Es wird lokal **kein LLM gestartet**. Der Befehl liest die Entscheidung,
erkennt ohne `--edit` die benötigten Landmarken automatisch und führt genau
den angegebenen Regler aus. Für das Beispiel lautet die Bestätigung:

```text
Ich habe die Nasenbreite leicht reduziert.
Ergebnis: C:\...\data\warping\runs\...\result.png
```

Die automatische Erkennung verwendet die vorhandene separate MediaPipe-
Umgebung und ihr lokales Modell. Falls diese fehlen:

```powershell
.venv/Scripts/python.exe -m src.landmarks.setup
```

Es wird beim Anwenden kein Modell automatisch aus dem Netz geladen.
Automatisch unterstützt sind **Nase, Augen, Augenbrauen, Lippen, Oberlippe,
Unterlippe und Mund**. Für Ohren, Gesichtskontur, Haare, Hals und Kleidung
sind weiterhin vorhandene, bildgebundene Annotationen nötig:

```powershell
.venv/Scripts/python.exe -m src.llm_edit --instruction .cache/warping_instruction.json --image PFAD_ZUM_ORIGINALBILD --edit PFAD_ZUR_EDIT_JSON
```

`--edit` kann für unterschiedliche Merkmale mehrfach angegeben werden.
Explizite Annotationen werden verwendet; eine falsche oder unvollständige
Datei wird nicht still durch neue automatische Punkte ersetzt.
Das Originalbild muss zum Fingerabdruck der Annotation gehören.

Nur die importierte Anweisung prüfen, ohne Bildbearbeitung:

```powershell
.venv/Scripts/python.exe -m src.llm_edit --instruction .cache/warping_instruction.json --interpret-only
```

### 3. Ergebnis finden

Standardziel:

```text
data/warping/runs/<Branchkennung>/llm-<Merkmal>/<UTC-Zeitstempel>/<Bildname>/
```

Der absolute Pfad wird nach jeder erfolgreichen Änderung ausgegeben. Ein
eigener Basisordner lässt sich mit `--output PFAD` wählen. Jeder Lauf erhält
einen neuen Zeitstempelordner. Das Eingabebild wird nicht überschrieben.

| Datei | Inhalt |
| --- | --- |
| `result.png` | Bearbeitetes Bild |
| `original.png` | Verwendetes Original |
| `comparison.png` | Vorher/Nachher-Vergleich |
| `edit.json` | Bildgebundene Landmarken und tatsächlich aufgelöste Parameter |
| `run.json` | Metriken und Laufprotokoll |
| `instruction.json` | LLM-Entscheidung, Ursprungstext, Modellmetadaten, Zahlenwerte und Bestätigung |

Bei Rückfragen/Nichtänderungen wird kein Ausgabeordner erzeugt. Automatisch
erzeugte Landmarken-Zwischendateien liegen temporär und werden nach dem Aufruf
entfernt; die tatsächlich benutzten Punkte bleiben im gespeicherten `edit.json`.

## Technischer Vertrag und Begründung

`instruction_file.py` versteht drei Formate:

1. Den Colab-Export `type: "warping_request"`, Schema-Version 1, mit Text,
   Modellherkunft, validierter Entscheidung und ursprünglicher JSON-Rohantwort.
2. Den bestehenden Entscheidungsrahmen mit `status`, `instruction`, `reason`.
3. Die kompakte semantische Antwort mit `action`, `intensity`, `selection`.

Ein vollständiger Benchmark-Bericht ist keine einzelne Anweisung und wird
abgelehnt. Beim Colab-Export müssen Rohantwort und Entscheidung übereinstimmen.
Die erlaubten Regionen, Operationen, Richtungen, Intensitäten, Seitenauswahlen
und Statuskombinationen werden vor der Bildbearbeitung mit dem vorhandenen
Projektvalidator geprüft. Zusätzliche numerische Felder in der Anweisung
werden nicht angenommen.

`apply_instruction.py` behandelt Rückfragen zuerst. Erst bei einer gültigen
Bearbeitung werden Bild und Annotationen benötigt. Ohne explizite Annotation
wird die vorhandene Landmarken-CLI in ihrer eigenen Umgebung ausgeführt;
der anschließende normale Runner prüft erneut Bildfingerabdruck, Geometrie
und die Vollständigkeit der angeforderten Bildseiten.

Die Zahlenzuordnung bleibt in `catalog.py`, die Bildbearbeitung in `runner.py`.
Damit gibt es für importierte und lokal interpretierte Anweisungen dieselbe
Warping-Mathematik. Beispielsweise wird:

```json
{"action":"nose.width.decrease","intensity":"small","selection":"all"}
```

zu `nose.width = 0.92`, ausgehend vom neutralen Wert 1. Die nominalen
Faktorabstände für leicht/mittel/stark sind jetzt 0,08/0,16/0,24. Bei engeren
Reglergrenzen werden alle drei Abstände proportional verkleinert. Für die
Nasenbreite ergibt das 0,92/0,84/0,76, jeweils innerhalb der Untergrenze 0,65.
Winkel, Verschiebungen und Blickrichtung besitzen ihre bestehenden eigenen
Einheiten und Grenzen. Geometrische Begrenzungen können eine Änderung weiter
abschwächen; das meldet die Bestätigung. Alte Zahlen aus einem geladenen
Annotationsrezept überschreiben die neue Anweisung nicht.

Der Modellprompt und die eingefrorenen Benchmarkfälle wurden für diese
Verbindung nicht verändert. Der gemessene Colab-Bericht bleibt weiterhin
mit `review_colab` prüfbar. Diese Anbindung ergänzt noch keinen mehrstufigen
Dialog und keine kumulative Bildbearbeitung: Jede Anweisung bezieht sich auf
das ausdrücklich übergebene Originalbild und dessen neutrale Regler.

## Tatsächlich geprüft

Alle **20 automatisierten Tests** bestehen, darunter sechs neue Prüfungen für
den Übergang vom Colab-Export zum Warping: echte CLI-Bildbearbeitung samt
Modellherkunft, Zurückweisen widersprüchlicher Rohantworten und manueller
Zahlenfelder, Rückfragen ohne Bildzugriff, fehlende automatische Unterstützung,
Import der beiden bestehenden JSON-Formate und Ausführen der Notebook-
Exportzelle mit anschließender lokaler Importprüfung.

Zusätzlich wurden **drei echte gespeicherte Qwen3-14B-Antworten** aus dem
ausgewerteten Colab-Lauf auf `data/segmentation_test/05333.png` angewendet.
Für jede wurden die Landmarken automatisch neu erkannt; es wurden weder
Annotationen noch Warping-Zahlen manuell übergeben:

| Gespeicherter Wunsch | Ergebnis | Veränderte Pixel |
| --- | --- | ---: |
| Nase ganz leicht verengen | Nasenbreite leicht reduziert | 65.507 |
| Gesamte Augen moderat vergrößern | Beide Augen mittel vergrößert; geometrisch auf 97 % der angeforderten Bewegung begrenzt | 41.890 |
| Untere Lippe etwas dicker | Unterlippendicke leicht erhöht | 25.661 |

Das Originalbild blieb in allen drei Fällen bytegleich. Die Augen- und
Lippen-Testausgaben waren temporär und wurden entfernt. Das Nasenbeispiel
bleibt zur Ansicht unter
`data/warping/runs/llm-487b9104/llm-nose/20261123T095530_409462Z/05333/`
erhalten, einschließlich der angewendeten Importdatei `llm_request.json`.
Die Pixelzahlen bestätigen eine wirksame technische Bearbeitung und sind
kein anatomischer Qualitätsmaßstab.

Das waren Wiederholungen tatsächlich erzeugter 14B-Entscheidungen, **keine
neuen GPU-Inferenzen**. Die neue Exportzelle wurde lokal mit einer gespeicherten
Antwort geprüft. Ein weiterer durchgehender Live-Lauf in der Colab-Sitzung
ist aus dieser Umgebung nicht möglich.

## Deutlicher abgestufte Faktoren

Auf Wunsch wurden nach den oben protokollierten Bildtests die drei
proportionalen Faktorstufen von ±0,03/0,06/0,10 auf nominal ±0,08/0,16/0,24
erhöht. Die Änderung sitzt ausschließlich in der zentralen Zahlenzuordnung
`catalog.py`; weder LLM noch JSON-Format müssen dafür geändert werden.
Bestehende exportierte Anweisungen verwenden beim erneuten Anwenden die neuen
Werte. Alte gespeicherte Bilder und ihre protokollierten Zahlen bleiben erhalten.

Einfaches Abschneiden jeder Stufe würde bei engen Reglern mittel und stark
zusammenfallen lassen. Deshalb bleibt die proportionale Anpassung aller drei
Abstände an die zulässige Grenze aktiv. Beispiel Nasenbreite reduzieren:

| Stufe | Vorher | Jetzt |
| --- | ---: | ---: |
| leicht | 0,97 | 0,92 |
| mittel | 0,94 | 0,84 |
| stark | 0,90 | 0,76 |

Drehungen, normalisierte Versätze, Pixelversätze und Blickrichtung behalten ihre
jeweiligen bisherigen Werte; 0,2 wäre dort eine andere Einheit und Wirkung.
Die zusätzliche geometrische Bewegungsbegrenzung bleibt ebenfalls aktiv.
Wie deutlich die Stufen im fertigen Bild auseinanderliegen, hängt deshalb
weiterhin vom Gesicht und seinen Landmarken ab.

Die zunächst versuchten nominalen Abstände 0,2/0,4/0,6 wurden im echten
Nasen-Bildtest bei „stark“ geometrisch auf etwa 70 % der angeforderten Bewegung
begrenzt; mittel und stark lagen dadurch im Ergebnis dicht beieinander.
Die gewählten 0,08/0,16/0,24 erzeugten auf demselben Bild drei verschiedene
Ergebnisse ohne zusätzliche Bewegungsbegrenzung. Die mittlere absolute
Pixeldifferenz zum Original stieg von 0,337 über 0,5244 auf 0,6805
(8-Bit-RGB-Werte über das gesamte Bild gemittelt). Das ist eine technische
Prüfung der Abstufung auf diesem Bild, keine allgemeine Wahrnehmungsbewertung.
Alle 20 automatisierten Tests bestehen weiterhin. Ein dadurch sichtbar
gewordener Rundungsfehler an Reglergrenzen wurde ebenfalls behoben: Der
berechnete Endwert wird gegen minimale Fließkommaüberschreitungen begrenzt.
