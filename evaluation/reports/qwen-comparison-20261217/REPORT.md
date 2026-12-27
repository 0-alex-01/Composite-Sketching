# Qwen: gemeinsamer Vergleich der drei vollständigen Läufe vom 17.12.2026

Qwen3-14B erzielt mit **79/116 (68,10 %)** die höchste exakte Trefferzahl. Qwen3-4B-Instruct-2507 liegt mit **71/116 (61,21 %)** acht Fallinstanzen dahinter und benötigt in diesem Test etwa die halbe mediane Antwortzeit. Qwen2.5-1.5B-Instruct erzielt 6/116. Alle 348 Modellantworten sind diesmal formal vertragsgültiges JSON; es gibt keine GPU-Abbrüche oder abgeschnittenen Antworten.

Die Rohantworten wurden erneut eingelesen, validiert und mit den unveränderten Sollantworten verglichen. Die Nachrechnung bestätigt alle gespeicherten Trefferzahlen. Es wurden keine neuen Modellrequests ausgeführt und keine ursprünglichen Bewertungen überschrieben.

## Gesamtergebnis

| Modell | Exakt korrekt | Quote | Abweichend vom Soll | Ungültig / technisch gescheitert | Mediane Antwortzeit |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-1.5B-Instruct | 6/116 | 5,17 % | 110 | 0 | 4,54 s |
| Qwen3-4B-Instruct-2507 | 71/116 | 61,21 % | 45 | 0 | 10,37 s |
| Qwen3-14B | 79/116 | 68,10 % | 37 | 0 | 21,29 s |

Antwortzeit ist der Median der vollständigen Auftragsinterpretation nach den fünf vorgeschalteten Kontrollfällen. Modellladen und Gewichtsdownload sind nicht enthalten. Die Kontrollen zählen nicht zusätzlich in die Quote. Die Auswertung misst die erste Modellantwort unter dem Projektvertrag, keine Bildqualität und nicht den vollständigen Dialog mit seinen zusätzlichen Prüfungen und Wiederholungsversuchen.

## Sind die drei Läufe vergleichbar?

Die ZIPs dokumentieren denselben Quell-SHA `0751f5e6db91d4643222ddc36d6536157c9cb4389a42dd7ec826b0647ce2f542`, dieselben Falllisten und dieselben Hashes für Systemprompt, JSON-Schema und Validator. Die verwendeten Modellrevisionen sind je Profil fixiert. Übereinstimmend protokolliert sind:

- Tesla T4, Python 3.12.16, Torch 2.11.0+cu128, CUDA 12.8.
- Transformers 4.57.1, bitsandbytes 0.48.2, LM Format Enforcer 0.11.3.
- NF4 mit Double Quantization und FP16-Rechnung; Greedy, Seed 42, Thinking aus.
- Kontextlimit 8192, Ausgabelimit 384 Tokens; jede Antwort endet regulär mit EOS.
- `face-actions-v1.5`, `coherent-envelope-v1`, `sdpa_explicit_kv_v1`.

Damit ist der gemeinsame Vergleich der hier gewählten Modellprofile möglich. Es ist kein isolierter Versuch ausschließlich zum Effekt der Parameterzahl: Insbesondere 4B verwendet die Instruct-2507-Fassung. Die Ergebnisse begründen keine allgemeine Rangfolge für andere Aufgaben.

## Warum 4B nahe an 14B liegt

| Art der Sollentscheidung | Fälle | 1.5B korrekt | 4B korrekt | 14B korrekt |
| --- | ---: | ---: | ---: | ---: |
| Bearbeitungsauftrag | 92 | 3 | 60 | 61 |
| Rückfrage, Nichtänderung oder Hilfe | 24 | 3 | 11 | 18 |

Bei den Bearbeitungswünschen beträgt der Unterschied nur einen Treffer. Sieben der acht zusätzlichen Gesamttreffer von 14B entstehen bei Nichtbearbeitungsentscheidungen. Die Modelle lösen dabei unterschiedliche Fälle:

| Vergleich 4B / 14B | Fälle |
| --- | ---: |
| Beide korrekt | 50 |
| Nur 14B korrekt | 29 |
| Nur 4B korrekt | 21 |
| Beide abweichend | 16 |

14B ist damit nicht in jedem Fall überlegen. Es trennt beispielsweise Nasenrücken, Nasenflügel, Kinn und Kiefer häufiger richtig und erkennt notwendige Rückfragen besser. 4B setzt mehrere klare Wünsche unmittelbar korrekt um, bei denen 14B unnötig nachfragt.

Der Vergleich mit dem vorherigen fehlerhaften 4B-Lauf erklärt außerdem den sichtbaren Sprung von 11 auf 71 gültige Gesamttreffer: **In genau denselben 71 Fallinstanzen war die strukturierte Zielentscheidung schon vorher passend.** Die neue Grammatik beseitigt bei 60 Bearbeitungsaufträgen die widersprüchlichen Rahmenfelder. Die Menge der passenden Zielentscheidungen hat sich in diesem konkreten Wiederholungslauf nicht geändert. Das ist eine anhand der gespeicherten Antworten geprüfte Feststellung, keine rückwirkende Änderung der alten strengen Quote.

## Welche Fehler bleiben?

Jede nicht exakt passende Antwort wird hier genau einer Hauptkategorie zugeordnet. Mehrere abweichende Werkzeugfelder innerhalb eines Auftrags zählen zusammen als eine Fallinstanz.

| Abweichung | 1.5B | 4B | 14B |
| --- | ---: | ---: | ---: |
| Werkzeugparameter weichen ab | 15 | 27 | 6 |
| Rückfrage trotz eindeutigem Bearbeitungswunsch laut Projektvertrag | 19 | 1 | 25 |
| Nichtänderung statt verlangter Änderung | 50 | 4 | 0 |
| Hilfe statt verlangter Änderung | 5 | 0 | 0 |
| Bearbeitung trotz erwarteter Rückfrage/Nichtänderung | 10 | 7 | 2 |
| Rückfrage, aber anderer Grund als erwartet | 3 | 4 | 3 |
| Andere Nichtbearbeitungsentscheidung | 8 | 2 | 1 |
| **Summe** | **110** | **45** | **37** |

**14B fragt zu häufig nach.** 25 seiner 37 Abweichungen sind Rückfragen bei Wünschen, die der Projektvertrag als eindeutig definiert: etwa „Die Augen größer“, „Beide Lippen dünner“, „Die Haare glatter“ und „Beide Augenbrauen sind deutlich dicker“. Das sind keine JSON-Fehler. Das Modell liefert eine gültige, aber für diesen Vertrag unnötige Rückfrage. Insbesondere verallgemeinert es Mehrdeutigkeitsregeln auf bereits klare Angaben.

**4B wählt häufiger einen falschen Regler oder Umfang.** Bei 21 Fallinstanzen weicht mindestens die Operation ab. Beispiele sind `nose.width` statt `nose.bridge_width`, `nose.width` statt `nose.alar_width`, `eyes.width` statt `eyes.size` und `face.jaw_width` statt `face.chin_length`. Bei zwei Fällen wird eine ausdrücklich genannte Bildseite durch `selection=all` ersetzt. Feldzahlen überschneiden sich und dürfen nicht als zusätzliche Fallzahlen addiert werden.

**1.5B unterlässt häufig eine verlangte Bearbeitung.** In 50 der 92 Bearbeitungsfälle gibt es `noop` aus, in weiteren 19 eine Rückfrage und in fünf Fällen Hilfe. Es erzeugt nun zwar vertragsgültige Antworten, löst die Aufgabe unter diesem umfangreichen Vertrag aber weiterhin selten richtig.

## Beispiele aus der Nachprüfung

| Fall | Soll | 4B | 14B | Einordnung |
| --- | --- | --- | --- | --- |
| L03: „Nur den Nasenrücken schmaler“ | `nose.bridge_width decrease` | Ganze Nase: `nose.width decrease` | Korrekt | 14B trennt den Teilbereich richtig. |
| L07: „Die Augen größer“ | `eyes.size increase`, beide | Korrekt | Fragt, ob beide Augen gemeint sind | 4B korrekt; unnötige 14B-Rückfrage trotz Pluralregel. |
| L25: „Das bildlinke Auge größer“ | Nur bildlinks | Verändert beide Augen | Fragt erneut nach der Seite | Beide verfehlen den Vertrag; nur 4B würde mit diesem Auftrag unmittelbar den falschen Umfang verändern. |
| L36: „Den Bart entfernen“ | Bartentfernung | `noop` | Korrekt | Eine klare Aufforderung wird bei 4B als Nichtänderung fehlinterpretiert. |
| D14: Nach Kieferwunsch „rechts“ | Grenze erklären; einseitiger Kiefer ist nicht unterstützt | Ganzen Kiefer verschmälern | Bildrechtes **Ohr** verschmälern | Schwerer Zuordnungsfehler bei beiden; 14B wählt sogar einen anderen Körperbereich. Zusätzliche Dialogprüfungen sind hier wichtig. |
| F02: „Kinnbreite vergrößern“ | `face.chin_width increase` | `face.jaw_width increase` | Ebenfalls `face.jaw_width increase` | Beide verwechseln Kinn und Kiefer. |
| L16 / D08: „Den Mund schmaler“ | `mouth.width decrease` | `lips.width decrease` | Rückfrage | Bei 4B ein nachgewiesener Regleralias; siehe unten. |

Alle **66 Fälle, bei denen mindestens eines der beiden Qwen3-Modelle abweicht**, stehen mit Sollauftrag, tatsächlichen Aufträgen und vollständigen Rückfragen in [fehlervergleich.md](fehlervergleich.md). Darunter sind 29 Fälle nur mit korrektem 14B, 21 nur mit korrektem 4B und 16 gemeinsame Fehler.

## Nicht jede Abweichung bedeutet eine falsche Bildänderung

### Zwei 4B-Fallinstanzen verwenden einen geometrisch gleich berechneten Regler

Bei L16 und D08 handelt es sich um denselben Modellrequest „Den Mund schmaler“. 4B verwendet `lips.width` statt `mouth.width`. Der Mundadapter delegiert diese Berechnung an die Lippengeometrie; Breitenparameter, Kontrollpunkte und Transformation stimmen dabei überein. Das wurde mit den aktuellen Adaptern auf identischen festen Landmarken für beide Richtungen und alle drei Intensitäten geprüft: maximale numerische Differenz jeweils null. Es wurden keine Bilder erzeugt oder bearbeitet.

Diese beiden Fallinstanzen sind deshalb keine überzeugenden Beispiele für eine tatsächlich falsch berechnete Mundbreite. Die Originalquote bleibt **71/116**; ergänzend werden die **zwei Alias-Fallinstanzen bzw. ein unterschiedlicher Request** ausgewiesen. Diese Diagnose wird nicht stillschweigend mit der strengen Quote vermischt. Die Prüfung belegt die gleiche Breitenberechnung auf gleichen Kontrollpunkten und ersetzt keine Messung der gesamten Bildausgabe. Belege: [adapter-aliases.json](adapter-aliases.json), [Mundadapter](../../../src/warping/mouth/shapes.py), [Lippenadapter](../../../src/warping/lips/shapes.py).

### Ein anderer Rückfragegrund ist oft weniger schwerwiegend

Bei D16 liefern beide Qwen3-Modelle eine Rückfrage mit `ambiguous_side`, erwartet ist `unsupported`. Damit wird keine Bildbearbeitung freigegeben. Der 4B-Fragetext erklärt bereits, dass die Kieferkontrolle die ganze Kontur betrifft; der Grundcode passt dennoch nicht. Sein Text bricht zudem am Schema-Zeichenlimit mitten im Satz ab, obwohl die JSON-Ausgabe regulär endet.

Bei L60 reagiert 14B mit Hilfe statt `clarify.unsupported`; 4B fragt allgemein nach dem Änderungswunsch. Beide führen den verlangten Programmcode nicht aus und geben keinen Bildauftrag frei. Die Abweichung vom Sollvertrag ist hier deutlich anders zu bewerten als die falsche Ohrbearbeitung in D14.

Die genaue Rückfrageformulierung muss trotzdem geprüft werden: Ein passender Status allein garantiert keine hilfreiche Antwort. Deshalb werden hier nicht pauschal alle Rückfragen als gleichwertig erklärt.

### Intensitätskonventionen können die strenge Quote beeinflussen

Bei L42 („ziemlich volle Wangen“) erwartet die Fallliste `strong`; 14B trifft Werkzeug, Bereich und Richtung, wählt jedoch `small`. Bei L62 („Noch etwas mehr“ nach einer mittleren Änderung) erwarten die Sollwerte einen kleinen zusätzlichen Schritt; 4B übernimmt `medium`, 14B wählt `strong`. Beide Fälle enthalten eine Intensitätsabweichung und keinen Wechsel zu einem anderen Gesichtsbereich.

Gerade „ziemlich“ ist keine objektiv normierte Stärke. Die Sollkonvention sollte vor einem künftigen unabhängigen Test eindeutig dokumentiert werden. Die Sollwerte dieses abgeschlossenen Laufs werden nicht nachträglich angepasst.

### Auch ein automatischer Treffer kann eine schlechte Rückfrage enthalten

L59 („Eine Narbe hinzufügen“) zählt bei 14B und 1.5B als korrekt, weil `clarify.unsupported` ausgegeben wird. Der 14B-Text fragt aber nach Ort und Aussehen der Narbe, statt die fehlende Unterstützung klar zu erklären. 1.5B behauptet sogar, es könne eine Narbe hinzufügen oder entfernen. Die automatische Quote prüft Status und Grund, nicht die fachliche Qualität des freien Fragetextes. Sie ist daher keine vollständige Messung der Dialogqualität.

## Teilmengen und praktische Einordnung

| Testsatz | Fälle | 1.5B | 4B | 14B |
| --- | ---: | ---: | ---: | ---: |
| v13 | 74 | 5 | 45 | 49 |
| v14 | 20 | 1 | 10 | 10 |
| v15 | 22 | 0 | 16 | 20 |

Im Datensatz sind 104 bekannte Regressions- und zwölf Entwicklungsfälle enthalten, keine zurückgehaltenen Fälle. Auf den Entwicklungsfällen liegt 4B bei 10/12, 14B bei 8/12; auch das zeigt, dass das Gesamtergebnis nicht als durchgehende Überlegenheit verstanden werden sollte. Die Fallgruppen und Paraphrasen sind zudem nicht statistisch unabhängig.

116 Fallinstanzen enthalten 115 unterschiedliche Requests: L16 und D08 sind identisch und bei allen Modellen im strengen Vergleich falsch. Auf unterschiedlichen Requests ergeben sich 6/115, 71/115 und 79/115; die Reihenfolge ändert sich nicht.

Für diesen Vertrag ist 4B ein ernstzunehmender kleinerer Kandidat: ungefähr halbe Antwortzeit und ähnliche Trefferzahl bei Bearbeitungswünschen. 14B erreicht insgesamt mehr exakte Treffer und gibt seltener einen Bildauftrag frei, wenn eine Rückfrage/Nichtänderung vorgesehen ist (2 statt 7 Fälle). Die 25 unnötigen 14B-Rückfragen bleiben ein deutliches Bedienungsproblem. Eine pauschale Aussage „4B ist fast gleich zuverlässig“ würde die unterschiedlichen Fehlerrisiken ausblenden.

Gemessener maximaler PyTorch-Tensorspeicher während der Testfälle: etwa 1,45 / 3,35 / 10,48 GiB für 1.5B / 4B / 14B; reserviert etwa 1,54 / 3,81 / 11,11 GiB. Das ist nicht der gesamte GPU-Speicherverbrauch des Prozesses und keine Mindest-VRAM-Empfehlung. Die vollständige 14B-Ausführung auf der T4 ist durch diesen Lauf nun belegt.

## Dateien und Reproduktion

- [Gemeinsame Ergebnistabelle](poster/poster-table.csv). Die zugehörigen Poster-Grafiken sind erzeugte Exporte und lassen sich mit dem Reproduktionsskript erneut erstellen.
- [Fehlermuster als PNG](error-patterns.png), [PDF](error-patterns.pdf), [SVG](error-patterns.svg) und [CSV](error-patterns.csv).
- [Direkter Fehlervergleich 4B / 14B](fehlervergleich.md).
- [Alle 116 Fälle mit den drei Antworten](all-cases.csv); [alle 192 abweichenden Modellantworten einschließlich Roh-JSON](all-errors.csv).
- [Abweichende einzelne Werkzeugfelder](field-errors.csv); [Ergebnisse nach Testsatz, Split und Kategorie](group-metrics.csv).
- [Zusammenfassung und Prüfprotokoll](comparison-summary.json); Originaldateinamen und SHA-256 stehen außerdem in [run-info.json](run-info.json).
- [Reproduktionsskript](reproduce.py): vom Repository aus mit `.venv/Scripts/python.exe evaluation/reports/qwen-comparison-20261217/reproduce.py` ausführen. Kein Modelldownload, keine GPU nötig. Es liest JSON und führt keinen Python-Code aus den ZIPs aus.

Die Original-ZIPs werden lokal unter `evaluation/qwen_stuff/` aufbewahrt und nicht versioniert. Für eine erneute Nachrechnung müssen die in `run-info.json` genannten Archive dort bereitgestellt werden. Dieser Berichtsordner enthält die ausgewerteten Tabellen und Protokolle. Die eingebetteten Vertragsquellen werden lediglich als Daten verglichen.

Mögliche Posterbeschriftung: „Projektinterner Vergleich dreier Qwen-Profile auf 116 Fallinstanzen mit gemeinsamem deutschem Aufgabenvertrag und erzwungener JSON-Grammatik. Exakte Entscheidungsübereinstimmung: 5,2 %, 61,2 % und 68,1 %. Alle Antworten vertragsgültig. Bekannte Regressions-/Entwicklungsfälle; keine unabhängige Testmenge und keine Bildqualitätsmessung.“
