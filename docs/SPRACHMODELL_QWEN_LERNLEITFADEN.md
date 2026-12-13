# Die Sprachmodell-Komponente: Qwen verstehen und im Projekt erklären

Stand: 13. Dezember 2026. Diese Lernunterlage beschreibt den aktuellen integrierten Prototyp. Historische Experimente werden ausdrücklich getrennt behandelt. Aussagen zur Implementierung beziehen sich auf den hier verlinkten Code; Modellgrundlagen auf die verlinkten Primärquellen.

## 1. Welche Aufgabe hat Qwen bei uns?

Qwen interpretiert die sprachliche Absicht einer Person und beschreibt sie in einer begrenzten, maschinenlesbaren Form. Aus „Die Nase war etwas länger“ wird beispielsweise ein Auftrag, die Nasenlänge leicht zu erhöhen.

Qwen verändert selbst keine Pixel. Gesichtserkennung, Landmarken, Masken, Warping, Farbänderung und SDXL-Inpainting übernehmen andere Komponenten. Auch die Suche nach Startbildern mit CLIP/FaRL/SigLIP2 gehört zur separaten Retrieval-Komponente. Die sechs Retrieval-Varianten sind nicht die hier verglichenen Sprachmodelle.

Die verwendeten Qwen-Modelle bekommen in diesem Sprachpfad **Text und ausgewählten Dialogkontext, kein Gesichtsbild**. Sie können daher weder visuell prüfen, ob eine Nase bereits lang ist, noch beurteilen, ob das Ergebnis dem gesuchten Gesicht ähnelt. Sie sollen die gewünschte Änderung interpretieren.

Ein passender Fachbegriff ist **aufgabenorientiertes Dialogsystem mit semantischem Parsing**: Umgangssprache wird in eine strukturierte Bedeutung übersetzt. Unser JSON ist eine kleine domänenspezifische Auftragssprache für die vorhandenen Bildwerkzeuge.

## 2. Was für Modelle sind Qwen und die getesteten Varianten?

Qwen ist eine Modellfamilie des Qwen-Teams von Alibaba. Unsere drei Varianten sind vortrainierte, auf Anweisungen beziehungsweise Dialoge angepasste, autoregressive Transformer-Sprachmodelle mit dichten Modellarchitekturen. „Dicht“ bedeutet hier, dass sie nicht als Mixture-of-Experts-Modell nur ausgewählte Experten pro Token aktivieren. „B“ bezeichnet ungefähr Milliarden gelernte Parameter und nicht Dateigröße oder Kontextlänge. Die offiziellen Karten beschreiben die jeweiligen Architekturen und Fähigkeiten: [Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507), [Qwen3-14B](https://huggingface.co/Qwen/Qwen3-14B).

| Modell | Im Projekt verwendete Ausführung | Bedeutung für unser Projekt |
| --- | --- | --- |
| Qwen2.5-1.5B-Instruct | Historisch lokal auf CPU als GGUF Q4_K_M; im aktuellen Colab-Vergleich als HF-Modell mit NF4 | Kleiner Kandidat mit geringerer Speicherlast; historische Interpretation deutlich schwächer. |
| Qwen3-4B-Instruct-2507 | Historisch lokal auf CPU als GGUF Q4_K_M; aktuelles Colab-Profil mit NF4 | Mittlerer Kandidat und mögliche Alternative bei begrenztem GPU-Speicher. „2507“ kennzeichnet die konkrete Instruct-Fassung. |
| Qwen3-14B | Historisch und im aktuellen GPU-Pfad über Transformers, NF4 und FP16-Rechnung | Vorgesehener Hauptkandidat; historisch bester getesteter Kandidat, aber speicherintensiv. |

Qwen3-14B unterstützt Thinking- und Non-Thinking-Betrieb. Hier wird mit `enable_thinking=False` direkt eine kurze strukturierte Antwort erzeugt. Die konkrete Qwen3-4B-Instruct-2507-Fassung ist laut Modellkarte bereits eine Non-Thinking-Fassung. Das bloße Ausschalten von Thinking macht aus einem Modell keinen anderen Checkpoint. [Qwen3-14B](https://huggingface.co/Qwen/Qwen3-14B), [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507).

**GGUF, Q4_K_M und NF4:** GGUF ist ein Dateiformat für die lokale Inferenz, etwa mit llama.cpp. Q4_K_M und NF4 sind unterschiedliche Quantisierungsverfahren, die Gewichte mit reduzierter Genauigkeit speichern. Unsere NF4-Konfiguration nutzt 4-Bit-Gewichte, Double Quantization und FP16 für Berechnungen. Das spart Speicher, bedeutet aber weder exakt ein Viertel des gesamten Laufzeitspeichers noch identisches Verhalten zur unquantisierten Fassung. Aktivierungen, Zwischenspeicher und Software benötigen zusätzlich Platz. Die konkrete Konfiguration steht in [`colab_runtime.py`](../src/llm_edit/colab_runtime.py).

## 3. Wie funktioniert ein solches Sprachmodell?

Vereinfacht geschieht Folgendes:

1. Der Tokenizer zerlegt Systemanweisung, Nutzertext und Kontext in Tokens. Ein Token kann ein Wortteil, Wort oder Satzzeichen sein.
2. Der Transformer verarbeitet die bisherigen Tokens. Attention gewichtet Beziehungen zwischen Textstellen, etwa zwischen „Oberlippe“, „Dicke“ und „dünner“.
3. Das Modell berechnet Wahrscheinlichkeiten für das nächste Token und setzt die Antwort schrittweise fort: `P(nächstes Token | bisheriger Kontext)`.
4. In unserem GPU-Pfad wird Greedy-Decoding verwendet: Unter den durch die Formatvorgaben erlaubten Tokens wird jeweils das am höchsten bewertete gewählt.

Die Transformer-Grundlage ist in [Attention Is All You Need](https://arxiv.org/abs/1706.03762) beschrieben. Die konkreten Decoder-Architekturen stehen in den Qwen-Modellkarten aus Abschnitt 2.

Das Modell hat Sprachmuster bereits vor unserem Projekt gelernt. **Wir trainieren und fine-tunen es hier nicht.** Wir konfigurieren seine Inferenz und geben Regeln, Werkzeugbeschreibungen sowie Beispiele im Prompt vor. Dies heißt Prompting beziehungsweise In-Context Learning. Beispiele im Prompt ändern die Modellgewichte nicht. Auch ein geführter Dialog trainiert das Modell nicht automatisch nach.

## 4. Welche Ergebnisse haben wir tatsächlich?

Im Repository liegen drei historische `semantic-v1`-Berichte mit derselben Liste von 20 Testfällen:

| Historischer Lauf | Exakt richtige Interpretation | Bearbeitung, obwohl Rückfrage oder Nichtänderung gefordert war |
| --- | ---: | ---: |
| Qwen2.5-1.5B, GGUF Q4_K_M, CPU | 5/20 = 25 % | 4 |
| Qwen3-4B-Instruct-2507, GGUF Q4_K_M, CPU | 12/20 = 60 % | 5 |
| Qwen3-14B, NF4, Colab-T4 | 18/20 = 90 % | 2 |

Rohberichte: [1.5B](../src/llm_edit/experiments/qwen25_semantic_v1.json), [4B](../src/llm_edit/experiments/qwen3_semantic_v1.json), [14B](../src/llm_edit/experiments/qwen3_14b_semantic_v1.json). Methodische Details: [`MODELLVERGLEICH.md`](../src/llm_edit/MODELLVERGLEICH.md).

**Diese Zahlen sind keine Erfolgsquote des heutigen integrierten Prototyps.** Backend, Quantisierung und Hardware unterscheiden sich zwischen den historischen Läufen. Später wurden Prompt, Werkzeugumfang und Dialogregeln verändert. Insbesondere die damalige Regel zur Klärung von Bildseite/Körperseite unterscheidet sich von der heutigen Konvention „links/rechts = Bildansicht“. Die alten Sollwerte bleiben für diesen alten Benchmark bestehen.

Ein anderer Bericht mit 19/20 betrifft einen anderen Vertrag und darf nicht als Verbesserung auf derselben Messreihe dargestellt werden. Automatisierte Tests mit kontrollierten Modellantworten belegen zudem Anwendungslogik, nicht die Interpretationsleistung echter Qwen-Inferenz.

Das aktuelle Vergleichsnotebook [`qwen_comparison_colab.ipynb`](../evaluation/notebooks/qwen_comparison_colab.ipynb) bereitet alle drei Profile mit gemeinsamer NF4-Laufzeit vor. Es verwendet derzeit die getrennten Datensätze `language_cases_v13.json` mit 74 Fällen, `language_cases_v14_dialogue.json` mit 20 Fällen und `language_cases_v15_dialogue.json` mit 22 Fällen. Ihre Ergebnisse müssen mit echten Läufen erhoben werden; diese Unterlage erzeugt keine neuen Modellwerte.

## 5. Der Weg von unserem Satz zum Bildauftrag

```mermaid
flowchart TD
    A[Nachricht in der Browseroberfläche] --> B[Sitzung: Hilfe, Steuerung und Kontext]
    B -->|Bearbeitungswunsch| C[Systemprompt + Nutzertext + ausgewählter Kontext]
    C --> D[Qwen mit eingeschränkter JSON-Generierung]
    D --> E[JSON dekodieren und Vertrag validieren]
    E --> F[Bedeutung und Werkzeugbereich prüfen]
    F -->|Widerspruch| G[Ein erneuter Modellversuch]
    G --> F2[Erneut prüfen: Auftrag oder Rückfrage]
    F -->|gültig| H[Plan erstellen]
    F2 --> H
    H --> I{Status}
    I -->|clarify / help / noop| J[Antwort ohne Bildänderung]
    I -->|edit| K[Warping, Farbe oder Inpainting vorbereiten]
    K --> L[Erforderliche Vorschau / Maskenprüfung]
    L --> M[Ausführen, Ergebnis übernehmen, Verlauf speichern]
    B -->|erkannte Hilfefrage| J
```

Der aktuelle Prompt steht in [`src/face_actions/prompt.py`](../src/face_actions/prompt.py). Er enthält Regeln und Kontrastbeispiele, beispielsweise Nase insgesamt versus Nasenrücken oder Lippendicke versus Mundbreite. `system_prompt()` ergänzt den tatsächlichen Warping-Katalog. Der derzeitige Prompt heißt `face-actions-v1.5`; die JSON-Version ist weiterhin `schema_version=1`. Promptversion, Protokollversion und JSON-Version sind verschiedene Angaben.

Der Nutzertext bleibt eine Nutzernachricht. Er soll die Systemregeln nicht überschreiben können. Der Prompt allein ist dafür keine vollständige Absicherung: Schema, Validator und Ausführungsprüfungen begrenzen zusätzlich die erlaubten Wirkungen.

### Beispiel: „Mache die Nase etwas länger“

Ein passendes JSON nach dem aktuellen Vertrag lautet:

```json
{
  "schema_version": 1,
  "status": "edit",
  "action": {
    "tool": "warp",
    "region": "nose",
    "operation": "height",
    "direction": "increase",
    "intensity": "small",
    "selection": "all",
    "reference": "current"
  },
  "reason": null,
  "question": null
}
```

Hier bedeutet `height` der vorgesehene Nasenlängenregler. `reference=current` bedeutet Bearbeitung des aktuellen Bildstands. Qwen gibt keine beliebigen Pixelkoordinaten, Python-Befehle oder Dateipfade aus. Die Anwendung übersetzt `small`, `medium`, `strong` in begrenzte Werkzeugparameter. Landmarken und Bildgeometrie bestimmen anschließend, welche Bildstellen tatsächlich bewegt werden.

## 6. Wieso ist die Ausgabe JSON, und wie wird sie abgesichert?

Ein frei formulierter Satz wie „Ich mache die Nase länger“ ist kein zuverlässig ausführbarer Auftrag. JSON trennt Werkzeug, Zielregion, Operation, Richtung, Intensität und Auswahl. Dadurch lässt sich ein Auftrag prüfen, protokollieren und vergleichen.

Wir verwenden drei unterschiedliche Sicherungen:

| Ebene | Konkrete Umsetzung | Was sie nicht beweist |
| --- | --- | --- |
| Eingeschränkte Generierung | `lm-format-enforcer` begrenzt während der GPU-Generierung die zum JSON-Schema passenden Fortsetzungen. | Dass der erlaubte Auftrag den Nutzerwunsch richtig trifft. |
| Vertragsprüfung | `decode_semantic()` und `validate()` prüfen Felder, Kombinationen, erlaubte Regler und Seiten; doppelte JSON-Schlüssel werden abgewiesen. | Dass eine formal erlaubte Kieferänderung bei einem Kinnwunsch richtig wäre. |
| Inhaltlicher Bereichsabgleich | `scope_issue()` prüft ausgewählte bekannte Widersprüche zwischen Wunsch und Entscheidung. | Vollständiges Sprachverständnis oder Erkennung jedes möglichen Fehlers. |

Bibliotheksquelle zur eingeschränkten Generierung: [LM Format Enforcer](https://github.com/noamgat/lm-format-enforcer). Unser Code: [`contract.py`](../src/face_actions/contract.py), [`colab_runtime.py`](../src/llm_edit/colab_runtime.py), [`dialogue_policy.py`](../src/integrated_prototype/dialogue_policy.py).

Bei einem erkannten Widerspruch lässt `interpret_checked()` Qwen **einmal** mit einem konkreten Prüfhinweis erneut interpretieren. Bleibt der Widerspruch bestehen, folgt eine Rückfrage beziehungsweise Ablehnung der Ausführung. Die Prüfung ersetzt beispielsweise einen falschen Kieferauftrag nicht stillschweigend durch einen geratenen Kinnauftrag. Beide Modellversuche werden für die Nachvollziehbarkeit aufgezeichnet.

Wichtig: Ein formal korrektes JSON kann semantisch falsch sein. Die Formatbegrenzung beseitigt dieses Problem nicht.

## 7. Wie entstehen Rückfragen und andere Antworten?

| `status` | Bedeutung | Verhalten der Anwendung |
| --- | --- | --- |
| `edit` | Eine unterstützte Änderung wurde erkannt. | Auftrag vorbereiten; Erfolg erst nach tatsächlicher Ausführung melden. |
| `clarify` | Unklare, mehrdeutige oder nicht unterstützte Angabe. | `question` anzeigen, Ursprungswunsch und Rückfrage für die nächste Nachricht merken. |
| `help` | Frage nach verfügbaren Möglichkeiten. | Konkrete Optionen aus dem Werkzeugkatalog beschreiben; keine Bildänderung. |
| `noop` | Keine Änderung angefordert oder Änderung ausdrücklich verneint. | Keine Bildänderung und entsprechende Rückmeldung. |

Beispiel für eine Rückfrage:

```json
{
  "schema_version": 1,
  "status": "clarify",
  "action": null,
  "reason": "ambiguous",
  "question": "Meinst du dünnere Lippen oder einen schmaleren Mund?"
}
```

Qwen entscheidet anhand von Prompt und Kontext, welche Antwortart passt. Es gibt dafür **keinen gemessenen Konfidenzschwellwert**, etwa „unter 80 Prozent nachfragen“. Darüber hinaus kann die Anwendung eine unpassende Modellentscheidung zurückweisen oder selbst eine Rückfrage erzeugen. Das sichtbare Dialogverhalten ist deshalb die Leistung des Gesamtsystems.

### Wann ist eine Frage nach links oder rechts richtig?

Die folgende Tabelle beschreibt die beabsichtigte aktuelle Regel, keine Garantie fehlerfreier Modellinterpretation:

| Wunsch | Vorgesehenes Verhalten |
| --- | --- |
| „Ein Auge größer“ | Rückfrage zur Bildseite: Es fehlt die Auswahl innerhalb eines echten Paares. |
| „Das linke Auge größer“ | `image-left`; links/rechts meint standardmäßig die Ansicht im Bild. |
| „Die Augen größer“ / „beide Augen größer“ | Beide Augen, `all`; keine zusätzliche Seitenfrage. |
| „Die Augenbrauen höher“ / „die Ohren kleiner“ | Mehrzahl meint beide Bildseiten. |
| „Der Kiefer schmaler“ / „das Kinn spitzer“ | Gesamte benannte Kontur, `all`; keine Frage „welches Kinn?“. |
| „Nur rechts den Kiefer schmaler“ | Erklären, dass der vorhandene Regler die gesamte Kontur betrifft; Einverständnis dafür erfragen. Nicht rechts bestätigen und dann beide Seiten verändern. |
| „Die Oberlippe dünner“ | Oberlippe ist hier kein links/rechts-Paar; keine Seitenfrage. |

Diese Konvention steht sowohl im Prompt als auch teilweise in Schema und Prüfregeln. Für Irisfarben ist eine Bildseitenauswahl ebenfalls im Vertrag vorgesehen.

### Wie werden kurze Antworten und Themenwechsel behandelt?

[`IntegratedSession.interpret()`](../src/integrated_prototype/session.py) verwaltet eine offene Frage. Nach „Ein Auge größer“ → „Welche Bildseite?“ wird die Antwort „links“ gemeinsam mit Ursprungswunsch und Frage an das Modell gegeben. „Beide“ löst die Seitenauswahl auf, ohne automatisch Stärke oder Operation zu wechseln.

Ein neuer vollständiger Wunsch, beispielsweise „Die Unterlippe deutlich dicker“, soll die alte offene Frage ablösen. `replaces_question()` und `complete_wish()` erkennen dafür bestimmte Muster. Diese Regeln sind begrenzt und können unübliche Formulierungen übersehen.

Bei „noch etwas mehr“ kann der letzte bestätigte Auftrag als Kontext dienen. Das Modell erhält nicht automatisch den gesamten bisherigen Chat. Ein neuer vollständiger Wunsch soll weder die vorige starke Intensität erben noch versehentlich den letzten Regler wiederholen.

Mehrere klar getrennte, eigenständige Wünsche können im integrierten Sitzungsmanager in einzelne Aufträge zerlegt werden. Erst werden alle Teilaufträge geprüft, anschließend schrittweise vorbereitet. Das Qwen-JSON selbst beschreibt weiterhin genau einen Auftrag pro Interpretation. Unsichere Kombinationen benötigen eine Klärung.

## 8. Woher kommen ausführliche Hilfen und Erfolgsmeldungen?

Die Frage „Was kann ich am Kiefer ändern?“ soll verfügbare Möglichkeiten erklären, nicht die Kieferbreite verändern.

Im aktuellen integrierten Prototyp erkennt `capability_query()` bestimmte Hilfefragen bereits vor dem Modellaufruf. `capability_help()` erzeugt dann eine Antwort aus dem verfügbaren Katalog, zum Beispiel Kiefer schmaler/breiter oder kantiger/weicher, einschließlich Beispielen und der Grenze einer einseitigen Bearbeitung. Dies benötigt keinen Qwen-Aufruf. Falls Qwen selbst `status=help` liefert, verwendet die Sitzung ebenfalls diese Hilfefunktion.

Das zugehörige JSON ist:

```json
{
  "schema_version": 1,
  "status": "help",
  "action": null,
  "reason": "capabilities",
  "question": null
}
```

Die ausführliche Antwort muss also nicht in diesem JSON stehen: Der Status löst die katalogbasierte Antwort aus. So kann die Hilfe an den tatsächlichen Werkzeugumfang gebunden werden. Die Erkennung ist heuristisch; ungewöhnliche Hilfefragen oder Formulierungen mit „was“ und „kann“ können falsch eingeordnet werden. Das gehört in die Dialogtests.

Nach erfolgreichem Warping formuliert `edit_feedback()` eine verständliche Rückmeldung aus ausgeführtem Auftrag und Werkzeugergebnis. Dazu kann ein Hinweis auf begrenzte Bewegungsstärke kommen. **Qwen soll keine Erfolgsmeldung erzeugen, bevor ein Werkzeug tatsächlich erfolgreich war.** Für weitere Werkzeugarten kommen Rückmeldungen aus deren jeweiligem Ausführungspfad.

Ältere Dokumente unter `src/llm_edit/` beschreiben zum Teil den früheren Vertrag mit `action: "help.capabilities"`. Dieser ist nicht mit dem aktuellen `status: "help"`-Vertrag zu vermischen.

## 9. Wie werden die JSONs ausgeführt?

[`plan_for()`](../src/face_actions/plans.py) übersetzt einen bereits validierten Auftrag in einen begrenzten Ausführungsplan:

| Werkzeug | Verwendung des Auftrags |
| --- | --- |
| `warp` | Übergabe an den vorhandenen Geometriepfad mit Regler, Richtung, Intensität und Auswahl. Gesichtserkennung und Warping berechnen die eigentliche Bildtransformation. |
| `color` | Umsetzung erlaubter Farbnamen beziehungsweise Helligkeitsrichtung in feste Farb- und Stärkeparameter. Masken begrenzen den Bereich. |
| `inpaint` | Erzeugen von Maskenanforderung, englischem Bildprompt und begrenzten SDXL-Parametern für freigegebene Bart- oder Haaränderungen. |

Qwen formuliert in diesem Pfad keinen beliebigen SDXL-Prompt. Beispielsweise wird `style=curly` in `plans.py` in eine kontrollierte Beschreibung lockiger Haare übersetzt. `color=current` fordert Farberhalt an; bei einem generativen Modell ist dies eine Zielvorgabe, keine mathematische Garantie identischer Haarfarbe.

Masken beziehungsweise erforderliche Geometrievorschauen werden vor der Anwendung geprüft. Die Sitzung kontrolliert außerdem, ob der vorbereitete Auftrag noch zum aktuellen Bildstand gehört. Änderungen, Interpretationen und Ausführungsdetails werden im Verlauf gespeichert; `export()` beziehungsweise `export_bundle()` stellen sie für den Export bereit.

## 10. Warum verwenden wir Qwen, und welche Alternativen gibt es?

Die Entscheidung ist eine nachvollziehbare **Projektentscheidung**: Qwen kann deutschsprachige Wünsche verarbeiten, seine Gewichte sind für eine eigene Laufzeit verfügbar, und der historische 14B-Lauf war unter unseren getesteten Kandidaten am stärksten. Eigene Inferenz ermöglicht die Kontrolle über Modellrevision, Prompt, Decoding und Protokollierung. Sie benötigt keinen kostenpflichtigen LLM-API-Schlüssel. Colab-GPU-Zeit kann trotzdem Kosten verursachen; eigene Inferenz bedeutet zudem keine pauschale Datenschutzgarantie. Modellfähigkeiten und Lizenzen: die drei offiziellen Modellkarten aus Abschnitt 2.

Eine allgemeine Überlegenheit von Qwen gegenüber anderen Modellfamilien haben wir nicht nachgewiesen. Auch „14B ist immer besser“ wäre aus unseren drei unterschiedlich betriebenen Konfigurationen nicht ableitbar.

| Alternative | Wie sie eingesetzt werden könnte | Was dafür noch zu prüfen wäre |
| --- | --- | --- |
| Regeln und direkte Regler | Unser `GermanInterpreter` dient bereits als getrennt gekennzeichneter regelbasierter Pfad; die UI erlaubt direkte Auswahl. | Begrenzte Flexibilität bei freier Sprache; faire Baseline separat auswerten. |
| Kleineres Qwen | 4B oder 1.5B über vorhandene Profile verwenden. | Aktuelle semantische Qualität, Latenz und gemeinsamer Speicherbedarf mit Bildmodellen. |
| Andere offene Instruct-Modelle | Beispielsweise Mistral oder Gemma mit eigenem Adapter und demselben Auftragsvertrag. | Deutsche Dialogqualität, Quantisierung, Lizenz und Ressourcen auf identischen Fällen. |
| Gehosteter LLM-Dienst | Text und Schema an einen externen Dienst senden. | Laufende Kosten, Datenübertragung, Verfügbarkeit und Reproduzierbarkeit. Im aktuellen Pfad nicht implementiert. |
| Speziell trainierter Intent-/Slot-Parser | Operation, Region, Seite und Intensität gezielt klassifizieren. | Benötigt geeignete annotierte Daten; geringere Flexibilität bei neuen Werkzeugen. |
| Fine-Tuning/LoRA | Ein geeignetes Basismodell auf unseren Auftragsdialogen anpassen. | Saubere Trainings-/Testtrennung und zusätzlicher Trainingsaufwand; hier bisher nicht umgesetzt. |

Konkrete mögliche Kandidaten sind [Mistral-7B-Instruct-v0.3 mit Function Calling](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3) und [Gemma-3-4B-IT](https://huggingface.co/google/gemma-3-4b-it). Das sind Beispiele für einen zukünftigen Vergleich, keine im Projekt nachgewiesenen Verbesserungen. Bei Gemma sind die eigenen Nutzungsbedingungen zu beachten.

## 11. Ist dieser Ansatz wissenschaftlich und professionell?

**Die Architektur ist für einen Forschungsprototyp fachlich gut begründbar.** Sie trennt sprachliche Interpretation, strukturierten Vertrag und Werkzeugausführung. Sie nutzt begrenzte Aktionen, erneute Validierung, Dialogzustand, Protokollierung und menschliche Kontrolle. Sprachmodelle mit Werkzeugen zu verbinden ist ein etabliertes Forschungsgebiet, etwa in [ReAct](https://arxiv.org/abs/2210.03629). Unser System ist jedoch keine vollständige ReAct-Implementierung mit freier Reasoning-/Aktionsschleife.

Die Architektur allein macht eine Arbeit noch nicht wissenschaftlich überzeugend und beweist keine Produktionsreife. Für die Auswertung sind insbesondere diese Trennungen wichtig:

1. **Formatkorrektheit:** Ist die Antwort gültiges JSON und vertragskonform?
2. **Semantische Korrektheit:** Stimmen Status, Werkzeug, Region, Operation, Richtung, Intensität und Seite mit der beabsichtigten Änderung überein?
3. **Dialogqualität:** Kommt eine Rückfrage genau dann, wenn sie nötig ist? Wird eine beantwortete Frage aufgelöst? Funktionieren Themenwechsel und Fortsetzungen?
4. **Ausführungsqualität:** Kann das Werkzeug den Auftrag ausführen, und erreicht das Bild die gewünschte Änderung bei ausreichendem Erhalt anderer Merkmale?
5. **Betriebsverhalten:** Wie unterscheiden sich erstmaliges Laden, normale Inferenz, Wiederholungsversuch und Wechsel zwischen Qwen und SDXL hinsichtlich Zeit und RAM/VRAM?

Für Poster oder Paper sollten Modellrevision, Quantisierung, Prompt-/Schemaversion, Fälle, Hardware, Rohantworten und Messgrenzen genannt werden. Entwicklungsfälle und nachträglich angepasste Beispiele sind keine unabhängigen Testfälle. Sobald ein Testfall zur Promptverbesserung genutzt wurde, ist er für spätere Behauptungen keine unberührte Prüfung mehr.

Sinnvolle nächste Untersuchungen wären ein eingefrorener Vergleich auf vorher ungesehenen deutschen Formulierungen, echte mehrstufige Dialoge sowie eine getrennte Bewertung der ersten Qwen-Antwort und des vollständigen Systems mit Prüfungen und Wiederholungsversuch. Für visuelle Ergebnisse braucht es zusätzlich die Bildbewertung; ein richtiges JSON reicht nicht.

Eine treffende Beschreibung für die Arbeit wäre:

> Der Prototyp verwendet ein vortrainiertes Qwen-Sprachmodell zur Interpretation deutschsprachiger Bearbeitungswünsche in einen versionierten JSON-Werkzeugvertrag. Eingeschränkte Generierung, Vertragsvalidierung und ausgewählte semantische Prüfungen begrenzen die anschließende Ausführung durch separate Bildbearbeitungswerkzeuge. Ein Sitzungsmanager verwaltet Rückfragen und Kontext; Hilfen werden aus dem verfügbaren Werkzeugkatalog erzeugt.

## 12. Wo finde ich welche Aufgabe im Projekt?

Alle Pfade sind vom Repository-Hauptordner aus angegeben. Die Links führen direkt zu den Dateien.

| Aufgabe | Datei oder Ordner |
| --- | --- |
| Aktueller Qwen-Systemprompt, Regeln und Beispiele | [`src/face_actions/prompt.py`](../src/face_actions/prompt.py) |
| Aktueller Vertrag, erlaubte Aktionen, JSON-Validierung | [`src/face_actions/contract.py`](../src/face_actions/contract.py) und [`action.schema.json`](../src/face_actions/action.schema.json) |
| Modellprofile, fixierte Revisionen, NF4, Chat-Template, Decoding und Format-Enforcer | [`src/llm_edit/colab_runtime.py`](../src/llm_edit/colab_runtime.py) |
| GPU-Aktionsinterpreter und Speicherprotokoll | [`src/face_actions/runtime.py`](../src/face_actions/runtime.py) |
| Einfrieren von Prompt, Schema und Code für die Qwen-Laufzeit | [`src/face_actions/prepare_colab.py`](../src/face_actions/prepare_colab.py) |
| Qwen-/SDXL-Lebenszyklus und Vorladen | [`src/integrated_prototype/model_pool.py`](../src/integrated_prototype/model_pool.py) |
| Dialogzustand, Kontext, offene Fragen, Vorbereitung und Anwendung | [`src/integrated_prototype/session.py`](../src/integrated_prototype/session.py) |
| Hilfekatalog, Bereichsprüfung, ein Wiederholungsversuch, Warping-Rückmeldungen | [`src/integrated_prototype/dialogue_policy.py`](../src/integrated_prototype/dialogue_policy.py) |
| Getrennt gekennzeichnete regelbasierte Sprachsteuerung, lokaler GGUF-Adapter | [`src/integrated_prototype/language.py`](../src/integrated_prototype/language.py) |
| JSON-Auftrag in Warping-, Farb- oder Inpainting-Plan übersetzen | [`src/face_actions/plans.py`](../src/face_actions/plans.py) |
| Reglerkatalog und geometrische Umsetzung | [`src/llm_edit/catalog.py`](../src/llm_edit/catalog.py), [`src/integrated_prototype/geometry.py`](../src/integrated_prototype/geometry.py) |
| HTTP-Verbindung und Browseroberfläche | [`src/integrated_prototype/browser.py`](../src/integrated_prototype/browser.py), [`static/app.js`](../src/integrated_prototype/static/app.js) |
| Vollständiger Colab-Prototyp und dessen Einstellungen | [`notebooks/final_workflow_colab.ipynb`](../notebooks/final_workflow_colab.ipynb), Generator [`final_colab.py`](../src/integrated_prototype/final_colab.py) |
| Vergleich der drei Sprachmodellprofile | [`evaluation/notebooks/qwen_comparison_colab.ipynb`](../evaluation/notebooks/qwen_comparison_colab.ipynb) |
| Sprachbewertung und Berichtsvergleich | [`evaluation/scripts/language_evaluation.py`](../evaluation/scripts/language_evaluation.py), [`compare_language_reports.py`](../evaluation/scripts/compare_language_reports.py) |
| Aktuelle zusätzliche Sprach-/Dialogfälle | [`v13`](../evaluation/datasets/language_cases_v13.json), [`v14`](../evaluation/datasets/language_cases_v14_dialogue.json), [`v15`](../evaluation/datasets/language_cases_v15_dialogue.json) |
| Mehrstufige Dialogauswertung mit Bildausführung | [`evaluation/scripts/dialogue_sequences.py`](../evaluation/scripts/dialogue_sequences.py) |
| Historische Drei-Modell-Ergebnisse und ihre Einschränkungen | [`src/llm_edit/MODELLVERGLEICH.md`](../src/llm_edit/MODELLVERGLEICH.md), [`experiments/`](../src/llm_edit/experiments/) |
| Regressionstests für die aktuelle Dialogpolitik | [`tests/test_dialogue_feedback.py`](../tests/test_dialogue_feedback.py) |

## 13. Fragen zum Lernen und für eine Präsentation

- Warum kann ein gültiges JSON trotzdem den falschen Regler auswählen?
- Welche Information liefert Qwen, und welche Information entsteht erst durch Landmarken oder Masken?
- Warum brauchen wir bei „ein Auge“ eine Rückfrage, bei „der Kiefer“ aber nicht?
- Was unterscheidet `status=help` von einer ausgeführten Bearbeitung?
- Welche Antworten entstehen aus dem Katalog statt aus freier Textgenerierung?
- Warum sind 18/20 historische Treffer keine heutige Systemgenauigkeit?
- Was müsste ein fairer Vergleich von 4B und 14B konstant halten?
- Warum bewirkt ein längeres Gespräch kein Training der Modellgewichte?

Die zentrale Antwort für das Verständnis lautet: **Qwen liefert eine Interpretation. Die Anwendung prüft, konkretisiert und führt sie aus. Die Qualität beider Teile muss getrennt und gemeinsam untersucht werden.**
