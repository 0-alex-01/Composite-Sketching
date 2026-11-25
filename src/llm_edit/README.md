# Lokales LLM: Text in Warping-Anweisungen übersetzen

Stand: 22. November 2026.

Der neue [interaktive Colab-Prototyp](../edit_demo/README.md) verbindet Bild,
Texteingabe, geladene Qwen3-14B-Inferenz und Warping in einer Notebook-Oberfläche.
Die Modell- und Warping-Logik wird aus diesem Bereich wiederverwendet; die
Oberfläche liegt separat unter `src/edit_demo`.

Neu vom 23. November: Die [Anbindung der Colab-JSON-Ausgabe an das Warping](WARPING_ANBINDUNG.md)
ist implementiert. `--instruction DATEI.json --image BILD` verarbeitet eine
exportierte Entscheidung ohne lokalen LLM-Start; unterstützte Landmarken werden
bei Bedarf automatisch erkannt. Die Anleitung beschreibt Export, Start und
Ergebnisdateien.

Ein separater [Modellvergleich mit Qwen3-4B](MODELLVERGLEICH.md) untersucht die
vollständige semantische Interpretation ohne deutsche Wortlisten oder
nachträgliche Richtungskorrekturen. Der experimentelle Einstieg ist
`--semantic`; die folgende Anleitung beschreibt weiterhin den bisherigen
regelgestützten Standardmodus.

Für den größeren Kandidaten gibt es ein vollständig vorbereitetes
[Qwen3-14B-Notebook für Google Colab](../../notebooks/llm_edit/README.md).
Der erste echte T4-Lauf erreicht 18/20 korrekte Antworten; zwei Wünsche führen
weiterhin zu einer Bearbeitung statt einer nötigen Rückfrage. Die vollständige
Auswertung steht im Modellvergleich. Der lokale Standardmodus bleibt unverändert.

## Modellwahl und Betrieb

**Qwen2.5-1.5B-Instruct, GGUF Q4_K_M** läuft direkt auf der CPU über
**llama-cpp-python 0.3.19**. Es gibt keinen Cloud-Aufruf, keinen Schlüssel und
keinen Webserver. Nach einmaliger Einrichtung funktioniert die Interpretation
offline; Text, Bild und Landmarken bleiben lokal. Es fallen keine laufenden
Nutzungsgebühren an. Eigenes Training oder Fine-Tuning ist nicht nötig.

Die Wahl berücksichtigt die geprüfte Umgebung: knapp 8 GB RAM und PyTorch ohne
CUDA. Die 4-Bit-Quantisierung benötigt wesentlich weniger Speicher als ein nicht
quantisiertes Modell. Die Laufzeit verwendet Memory-Mapping, höchstens vier
CPU-Threads und 8192 Tokens Kontext. Qwen unterstützt Deutsch und strukturierte
Ausgaben. Ein kleines Modell versteht dennoch nicht jede Formulierung korrekt;
die tatsächlichen Sprachtests und Grenzen stehen weiter unten.

Offizieller Modellstand:

- Repository: `Qwen/Qwen2.5-1.5B-Instruct-GGUF`
- Revision: `91cad51170dc346986eccefdc2dd33a9da36ead9`
- Datei: `qwen2.5-1.5b-instruct-q4_k_m.gguf`
- Größe: `1117320736` Bytes, rund 1,12 GB
- SHA256: `6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e`
- Lizenz laut offizieller Modellkarte: Apache 2.0

Die Datei liegt Git-ignoriert unter `.cache/llm/`. Einrichtung und erster
Modellstart pro Prozess prüfen den vollständigen Hash. Innerhalb eines Prozesses
wird das geladene Modell wiederverwendet.

## Einrichtung

Im Projektordner in PowerShell:

```powershell
uv sync --extra local-llm --locked
.venv/Scripts/python.exe -m src.llm_edit.setup
```

Die optionale Laufzeit wird aus dem ausdrücklich zugeordneten CPU-Wheel-Index
des llama-cpp-python-Projekts installiert. Hauptprojekt und Lockdatei enthalten
die genaue Version. Ohne `--extra local-llm` wird sie nicht installiert.
Der Download ist ein ausdrücklicher Einrichtungsschritt. Normale Interpretation
greift niemals auf das Netz zu und lädt fehlende Gewichte nicht nach.

Die Laufzeit und das Modell wurden auf dem Arbeitsrechner bereits eingerichtet.
Auf einem anderen Rechner sind die beiden Befehle erneut erforderlich.
Der erste Start und Wechsel zwischen Merkmalen können auf dem knappen
Arbeitsspeicher dieses Rechners einige zehn Sekunden dauern. Im gemessenen
Prüflauf lagen modellbasierte Antworten ungefähr zwischen 2 und 36 Sekunden;
der Modellstart war darin enthalten. Die früheren Entwicklungsdurchläufe
benötigten mit größerem Kontext zum Teil länger. Regelbasierte Rückfragen sind
praktisch sofort verfügbar. Das ist eine gemessene Größenordnung, keine feste
Latenzgarantie.

## Start und Bildvorbereitung

Nur die Textinterpretation ausführen:

```powershell
.venv/Scripts/python.exe -m src.llm_edit --interpret-only --text 'Nase etwas schmaler'
```

**`--interpret-only` speichert kein Bild.** Der Modus nennt dies beim Start.
Er zeigt ausschließlich die strukturierte Interpretation und gegebenenfalls
eine lesbare Rückfrage. Für ein Ergebnisbild den folgenden Bearbeitungsaufruf
ohne diese Option verwenden.

Mit Bild und vorbereiteten Landmarken:

```powershell
.venv/Scripts/python.exe -m src.llm_edit --image data/segmentation_test/05333.png --edit PFAD/ZUR/nose/edit.json --text 'Nase etwas schmaler'
```

Den Rezeptpfad ersetzen. Ohne `--text` fragt das Terminal nach der Änderung.
Es wird eine einzelne Anfrage ohne Gesprächsverlauf bearbeitet.

Für mehrere manuelle Tests ohne erneutes Laden des Modells:

```powershell
.venv/Scripts/python.exe -m src.llm_edit --interpret-only --interactive
```

`/exit` beendet die Eingabe. Mit Bild und Rezept funktioniert `--interactive`
ebenfalls. Jede Nachricht bleibt eine unabhängige Änderung des übergebenen
Eingabebilds; das ist noch kein kumulativer Dialogzustand. Ein Validierungsfehler
beendet den Terminalaufruf; die vorhandenen Ergebnisse bleiben gespeichert.

Die vorhandene automatische MediaPipe-Erkennung liefert passende Rezepte:

```powershell
.venv/Scripts/python.exe -m src.landmarks --image data/segmentation_test/05333.png --show
```

Die geschätzten Punkte in der Kontrollansicht prüfen. Die Rezepte werden bereits
vor der Kontrollansicht exportiert; kein Warping-Regler muss verändert werden.
Unterstützte Merkmale und Grenzen: [Landmarken-Anleitung](../landmarks/README.md).
Für andere Merkmale oder falsche Schätzungen die vorhandenen
[manuellen Editoren](../warping/README.md) verwenden.

Mehrere Annotationen desselben Bilds können mit wiederholtem `--edit` übergeben
werden. Sie machen mehrere Merkmale verfügbar, führen aber pro Nachricht nur
eine Änderung aus. `--catalog` zeigt alle erlaubten Operationen ohne Modellstart.
`--model PFAD` wählt optional eine andere lokale GGUF-Datei; deren Kompatibilität
mit dem verwendeten ChatML-Format und deren Qualität sind gesondert zu prüfen.

## Entscheidung und Validierung

Die Aufteilung ist bewusst hybrid: `rules.py` erkennt ausdrücklich genannte
deutsche Merkmale und Bildseiten, legt die Intensität fest und stoppt bekannte
Mehrfachwünsche, Negationen, Metaphern, Zahlenwünsche und unklare Fälle bereits
vor dem Modellstart. Ohne eindeutiges Merkmal wird nicht geraten. Mehrere
Intensitätswörter sind widersprüchlich; ohne Intensität gilt immer `small`.
Eine ausdrückliche Formulierung „nicht …, nur …“ erlaubt die positive Restanweisung;
andere Negationen führen konservativ zu keiner Bearbeitung.

Das LLM erhält den aktuellen Text und ausschließlich die Regler des erkannten
Merkmals. Es entscheidet weiterhin über die semantische Operation und Richtung,
beispielsweise Nasenspitze anheben gegenüber einer Drehung der ganzen Nase.
Intern erzeugt es einen vollständigen Code wie `{"change":"width/decrease"}`
oder `{"change":"unclear"}`. Eine lokale JSON-Grammatik erlaubt nur die
aufgezählten vollständigen Codes, sodass unvereinbare Teilfelder nicht entstehen.
Python erzeugt daraus die unten gezeigte vollständige Entscheidung und validiert
sie nochmals. Temperatur 0 und ein fester Seed reduzieren Zufallsvariation.
Nach höchstens 64 neuen Tokens wird beendet; ein Abbruch wird niemals ausgeführt.

Bereits aufgelöste Intensitäts- und Seitenausdrücke werden aus dem Modelltext
entfernt, damit sie die Auswahl des Reglers nicht beeinflussen. Eindeutige
Richtungswörter wie „schmaler“, „größer“ oder „anheben“ werden nach der Reglerwahl
zusätzlich anhand der Reglerbedeutung durchgesetzt. Beispielsweise ist „anheben“
für `tip_lift` positiv, für die Bildverschiebung `shift_y` dagegen negativ.
Dies korrigiert beobachtete Vorzeichenverwechslungen des kleinen Modells.
Für eindeutig benannte Gesamtgröße werden nur Größenänderungen angeboten, nicht
Augenabstand oder Irisgröße. Bei Brauen stehen innere/äußere Teildicken nur mit
entsprechendem Teilbezug zur Wahl; die gesamte Dicke ist der vorhandene `height`-
Regler. Ein ausdrücklich genannter Kragen verwendet die Kragenöffnung statt
einer Verbreiterung des gesamten Kleidungssegments. Diese Einschränkungen wurden
aus tatsächlich beobachteten lokalen Verwechslungen abgeleitet.

```json
{
  "status": "edit",
  "instruction": {
    "region": "nose",
    "operation": "width",
    "direction": "decrease",
    "intensity": "small",
    "reference": "current",
    "selection": "all"
  },
  "reason": null
}
```

Eine Rückfrage ist beispielsweise:

```json
{"status": "clarify", "instruction": null, "reason": "multiple_changes"}
```

Weitere Rückfragegründe sind `ambiguous`, `unsupported` und `metaphor`.
`noop` verwendet `no_change`. Anwendungscode erzeugt die Rückfragen aus festen
Texten. Bei Rückfragen und Nichtänderungen entstehen keine Ergebnisbilder.

Python prüft anschließend Pflichtfelder, Datentypen, Werte, unbekannte Felder,
Statuskonsistenz, Merkmals-/Operationskombination und Bildseitenauswahl.
Beispielsweise wird `nose/iris_scale` trotz gültiger Einzelbegriffe abgelehnt.
Das Schema garantiert die Form, nicht das richtige Verständnis des Wunsches.

Das Eingabebild wird nach EXIF ausgerichtet. Größe, Fingerabdruck, Regionsnamen
und Landmarken müssen zur Annotation passen. Die Kommandozeile prüft diese
Bindung bereits vor dem Modellstart. Alte Reglerwerte und explizite Zielgeometrien
aus Rezepten werden nicht übernommen.

## Umfang und Intensitäten

Der Katalog umfasst **136 numerische Regler**: Nase 16, Augen 16, Lippen 16,
Ohren 13, Gesicht 15, Hals 9, Augenbrauen 12, Haare 11, Kleidung/Kragen 10,
Mund 8, Oberlippe 6 und Unterlippe 4. Die Definitionen stammen aus den vorhandenen
Parameter-Dataclasses und `CONTROLS`. Der ältere Augenvertrag wird in `catalog.py`
explizit ergänzt. `--catalog` zeigt jeden Regler mit seiner Bedeutung.

Eine Änderung entspricht zunächst einem Regler. Zwei Seiten desselben Merkmals
dürfen gemeinsam verändert werden; Synonyme desselben Wunsches werden zusammengefasst.
Mehrere Regler oder Merkmale führen zur Rückfrage. Benannte, getestete Kombinationen
und Metaphern bleiben spätere Erweiterungen. Das Modell stellt keine freien
Parameterlisten zusammen. „Augen größer“ entspricht `eyes/size`, „Augen weiter
öffnen“ entspricht `eyes/opening`. „Nase kleiner“ ist mehrdeutig, weil die Nase
keinen einzelnen Größenregler besitzt.
Auch „Lippen dicker“ benötigt im vorhandenen Editor getrennte Ober-/Unterlippen-
Regler und führt zunächst zur Rückfrage; „Oberlippe dicker“ ist ein einzelner
Regler. „Augen runder“ erfordert mehrere Parameter und wird ebenfalls nicht
willkürlich auf einen Teilwunsch reduziert.

Bildseiten heißen `image-left` und `image-right`. Ein unklarer anatomischer
Seitenbezug soll eine Rückfrage auslösen. `all` verlangt bei gepaarten Merkmalen
zwei vorhandene gültige Seiten; eine fehlende Seite wird nicht ausgelassen.
Farben, Texturen, Hintergrund und echte 3D-Änderungen werden nicht unterstützt.
Schutzpolygone, Iris-Schutzmodus, Einflussradius und Zielpunkte bleiben technische
Einstellungen der vorhandenen Werkzeuge.

Das Modell liefert keine frei gewählten Zahlen. Python löst drei Stufen auf:

„Leicht“, „etwas“ und fehlende Intensität ergeben `small`; „mittel“ oder
„moderat“ ergeben `medium`; „deutlich“, „stark“ und „sehr“ ergeben `strong`.
Beispielsweise ist „Das bildrechte Auge deutlich größer“ eine starke Änderung.
„Das rechte Auge“ fragt zuerst nach der Bildseite, statt eine Stärke auszugeben.
„Mund sehr groß“ ist mehrdeutig: Der Mund besitzt keinen einzelnen Größenregler.
Statt nur die Breite zu ändern, fragt die Anwendung nach der gewünschten Änderung,
zum Beispiel Breite oder Öffnung. Ein Regressionstest entdeckte außerdem, dass
deutsches `ß` durch Unicode-Casefolding zu `ss` geworden war. Die Textnormalisierung
verwendet jetzt Kleinschreibung und erhält `ß`, damit Größenwünsche zuverlässig
von den nachfolgenden Regeln geprüft werden.

| Parameterart | Leicht | Mittel | Stark |
| --- | ---: | ---: | ---: |
| Faktor, neutral 1, vor Reglerbegrenzung | ±0,08 | ±0,16 | ±0,24 |
| Drehung | ±2° | ±4° | ±6° |
| Normalisierter Versatz | ±0,01 | ±0,02 | ±0,03 |
| Pixelversatz | ±1 % | ±2 % | ±3 % der Merkmalsausdehnung |
| Blickversatz | ±5 % | ±10 % | ±15 % des Irisradius |

Augenverschiebungen beziehen sich auf den Winkelabstand, gemeinsame Editoren auf
die größere Landmarkenausdehnung. Enge Grenzen skalieren alle drei Stufen
proportional herunter, sodass sie verschieden bleiben. Nasenbreite reduzieren
ergibt nun `0.92 / 0.84 / 0.76`, statt zuvor `0.97 / 0.94 / 0.90`.
Die größeren Faktorabstände machen die drei Stufen deutlicher unterscheidbar,
ohne die bestehenden Reglergrenzen zu erweitern. Winkel und Versätze behalten
ihre bisherigen Werte und Einheiten. Die Stufen sind technische Ausgangswerte, keine
auf jedem Gesicht gleich wahrgenommenen Größen.

Die geometrische Stärkebegrenzung bleibt aktiv. Eine Begrenzung wird bestätigt;
bei null veränderten Pixeln erfolgt keine Erfolgsmeldung. Nach erfolgreichem
Speichern lautet das Beispiel: „Ich habe die Nasenbreite leicht reduziert.“

## Referenz und Dateien

`current` bezeichnet ausschließlich das mit `--image` übergebene Bild. Jeder
Aufruf beginnt auf diesem Bild mit neutralen Parametern. Es gibt noch keinen
kumulativen Dialogzustand. Ein Ergebnisbild darf nicht mit verschobenen,
unpassenden Original-Landmarken kombiniert werden; der Fingerabdruck verhindert das.

Standardausgaben liegen Git-ignoriert unter `data/warping/runs/.../llm-MERKMAL/`.
`--output PFAD` setzt eine eigene Wurzel. Gespeichert werden `original.png`,
`result.png`, `comparison.png`, `edit.json`, `run.json` und `instruction.json`.
Letztere enthält Text, lokale Modelldatei, Interpretation, numerische Parameter
und Bestätigung. Ein eigenes Ausgabeziel gegebenenfalls selbst von Git ausschließen.

| Datei | Verantwortung |
| --- | --- |
| `local_model.py` | Modellidentität, Prüfsumme und CPU-Laden |
| `setup.py` | Einmaliger geprüfter Download |
| `interpreter.py` | Regeln, Grammatik, lokale Generierung und Validierung |
| `rules.py` | Eindeutige Merkmale, Seiten, Intensitäten und konservative Sperren |
| `catalog.py` | Regler, Stufen und Einheitenumrechnung |
| `runner.py` | Bildbindung, Warping und Ergebnisablage |
| `__main__.py` | Terminalaufruf und Vorprüfung |

## Tests und Grenzen

Die kleinen dauerhaften Vertragstests benötigen weder Modell noch Netzwerk:

```powershell
.venv/Scripts/python.exe -m unittest discover -s tests -p test_llm_edit.py -v
```

Sie prüfen ungültige Entscheidungen, Parsing, Grammatikübergabe, unvollständige
Ausgaben, Stärken aller Regler, Bildbindung, keine Bildzugriffe bei Rückfragen
und echte Nasenverformungen samt Artefakten. Temporäre Bilder werden entfernt.

Aus dem geometrischen Prüfstand bestehen 816 erfolgreiche synthetische
Verformungen aller Regler und 24 erfolgreiche Bearbeitungen echter Bilder mit
MediaPipe-Exporten. Diese belegen die Warping-Anbindung, nicht das Verständnis
des lokalen Modells.

Die **10 aktuellen Vertragstests bestehen**. Ein tatsächlicher Offline-Sprachlauf
prüfte **32 Formulierungen**, mit Beispielen aus allen zwölf Merkmalen. Die
22 Kernfälle bestanden vollständig. Unter zehn ergänzenden Fällen traten drei
Verwechslungen auf (Brauenteildicke, Kleidungs-/Kragenbreite und Augengröße/-abstand).
Für diese wurden die oben beschriebenen Kandidatenbegrenzungen ergänzt und ein
gezielter Nachtest ausgeführt: **4 von 4 erfolgreich** (die drei korrigierten
Formulierungen sowie erneut „Nase etwas schmaler“). Der gesamte 32er-Lauf wurde
danach nicht nochmals wiederholt; nachgetestet wurden die betroffenen Fälle.

Die vollständige lokale Text-zu-Bild-Prüfung ist erfolgreich: Die tatsächlich
vom lokalen Modell erzeugte Entscheidung zu **„Nase etwas schmaler“** wurde mit
einem realen MediaPipe-Export für `05333.png` an den Runner übergeben, ohne manuell
gewählte Warping-Zahlen. Es entstand ein bearbeitetes Bild mit **65507 veränderten
Pixeln**, voller angeforderter Stärke (`motion_scale=1.0`) und der Bestätigung
**„Ich habe die Nasenbreite leicht reduziert.“** Die Erkennung und Bearbeitung
erfolgten in getrennten lokalen Prozessen mit einer gespeicherten strukturierten
Zwischenausgabe; es gab keinen Remote-Aufruf. Die Testbilder, Annotationen und
Ergebnisse wurden anschließend automatisch aus dem temporären Verzeichnis entfernt.

Zu den Kernprüfungen gehörten die drei Nasenbreiten-Stärken, die Gegenrichtung,
Augengröße/-öffnung, Nasenspitzenlift, Lippenbreite, Kinnbreite, explizite Bildseite,
Synonyme, Mehrfachwünsche, unklare Wünsche, Metaphern, Negation, Zahlenwünsche und
nicht unterstützte Farbe. Die ergänzenden Fälle betrafen Ohren, Hals, Brauen,
Haare, Kragen, Mund, Ober-/Unterlippe und zwei längere Formulierungen.

Diese kleine Entwicklungssammlung ist keine unabhängige Qualitätsbenchmark.
Manche Formulierungen sind zugleich Promptbeispiele; vor allem seltene Regler,
unbekannte Umschreibungen, komplexe Negationen und ungewöhnliche Kombinationen
brauchen weitere manuelle Tests. Die deutschen Merkmalsregeln sind ausdrücklich
begrenzt; ein unbekannter Merkmalsname führt zur Rückfrage. Geometrisch ausführbar
bedeutet außerdem nicht, dass jede Änderung an jedem echten Gesicht gut aussieht.
Die einmaligen Sprachprüfskripte und ihre JSON-Zwischenergebnisse wurden nach
Übernahme dieses Berichts entfernt; nur die zehn kleinen Vertragstests und das
für den Betrieb notwendige Modell bleiben erhalten. Die optionale Installation
wurde außerdem mit `uv sync --extra local-llm --locked --offline --dry-run`
geprüft: Sie ist vollständig und würde keine Paketänderungen vornehmen.

Die erste lokale Variante mit dem vollständigen Katalog im Kontext beantwortete
nur 6 von 22 Prüffällen wie erwartet und wurde verworfen. Die Begrenzung auf ein
Merkmal und unabhängig durchgesetzte Regeln verbesserten dies auf 20 von 22;
die beiden übrigen Antworten enthielten ungültige Teilfeldkombinationen und
wurden vor dem Warping zurückgewiesen. Deshalb verwendet die endgültige Variante
vollständige Änderungscodes statt einzeln erzeugter Operation/Richtung-Felder.
Diese Durchläufe waren Entwicklungsprüfungen, keine unabhängige Benchmark.

## Quellen

- [Offizielle Qwen-Modellkarte: Deutsch und strukturierte Ausgaben](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
- [Offizielle GGUF-Dateien und Lizenz](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF)
- [llama-cpp-python: CPU-Wheels und grammatikbegrenzte JSON-Ausgabe](https://llama-cpp-python.readthedocs.io/en/latest/)
