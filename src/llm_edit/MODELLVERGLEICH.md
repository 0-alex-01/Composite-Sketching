# Modellvergleich: semantisches Verständnis statt wachsender Sprachregeln

Datum: 22. November 2026.

Ergänzung vom 23. November 2026: Der größere Folgetest wurde mit dem
[Qwen3-14B-Colab-Notebook](../../notebooks/llm_edit/README.md) ausgeführt. Der
bereitgestellte Bericht besteht die lokale Konsistenzprüfung und erreicht
**18/20 korrekte Antworten, davon 13/13 konkrete Bearbeitungen**, bei zwei
verbleibenden Bearbeitungsentscheidungen trotz erforderlicher Rückfrage.
Der vollständige Colab-Befund steht im Abschnitt „Colab-Folgetest“ weiter unten.

## Zentraler Nachteil der bisherigen Lösung

Das bisherige **Qwen2.5-1.5B-Instruct Q4_K_M** konnte den vollständigen
Warping-Katalog nicht zuverlässig auf natürliche Wünsche abbilden. Es verwechselte
beispielsweise Teilmerkmale mit ganzen Merkmalen, Operationen mit ähnlichen
Beschreibungen und teilweise die Richtung oder Intensität. Besonders problematisch
waren formal gültige Bearbeitungen bei Mehrfachwünschen, Metaphern und unklaren
Angaben: Eine gültige JSON-Struktur kann inhaltlich trotzdem falsch sein.

Die bisherige Anwendung fing diese Fehler mit `rules.py`, Merkmal-Wortlisten,
Intensitätsmustern, Auswahlregeln für Teilmerkmale und nachträglichen
Richtungskorrekturen ab. Das brachte die geprüften einfachen Fälle zum Laufen,
verlagerte aber wesentliche Sprachinterpretation in Python. Unbekannte Umschreibungen
konnten deshalb trotz brauchbarer Modellkenntnisse bereits vor dem Modell scheitern.
Eine lange Liste unterstützter Formulierungen ersetzt keine Verallgemeinerung.

Die früheren Erfolgszahlen der kombinierten Anwendung messen damit die Leistung
von Regeln und Modell zusammen. Sie dürfen nicht als Nachweis eigenständigen
Sprachverständnisses des kleinen Modells ausgegeben werden.

## Neues Modell und Ziel des Versuchs

Getestet wurde **Qwen3-4B-Instruct-2507 Q4_K_M**. Das Originalmodell besitzt laut
Hersteller vier Milliarden Parameter und ist ein reines Instruct-Modell ohne
zusätzliche Thinking-Ausgabe. Der Hersteller beschreibt Verbesserungen bei
Instruktionsbefolgung, Textverständnis und mehrsprachigen Aufgaben. Das begründet
die Auswahl als Kandidat; die Eignung für dieses Projekt wird separat gemessen.

Die verwendete GGUF-Quantisierung stammt von **bartowski**, nicht vom ursprünglichen
Qwen-Herausgeber. Modellstand und Datei sind reproduzierbar festgelegt:

- Originalmodell: `Qwen/Qwen3-4B-Instruct-2507`
- Quantisierungs-Repository: `bartowski/Qwen_Qwen3-4B-Instruct-2507-GGUF`
- Revision: `ae44f08e1392f39c0e474af10c3ff8355c8b6688`
- Datei: `Qwen_Qwen3-4B-Instruct-2507-Q4_K_M.gguf`
- Größe: `2497280736` Bytes, rund 2,50 GB
- SHA256: `2fde00ce69dd4899c70d020845e2638353015bba0fdf161b3eb965f2bca4464e`
- Lizenz des Originalmodells laut Modellkarte: Apache 2.0

Die Ausführung erfolgt lokal auf CPU mit `llama-cpp-python 0.3.19`. Es wurde
kein Training vorgenommen. Die Modellgewichte verändern sich durch den Versuch
nicht. Verbesserung soll aus dem stärkeren vortrainierten Modell und einer
klaren Aufgabenbeschreibung entstehen.

## Wie die neue Interpretation arbeitet

Der neue Einstieg ist `semantic.py`. Er erhält den unveränderten Nutzertext und
den vollständigen Katalog der 136 Regler mit ihren Beschreibungen. Das Modell
wählt eigenständig:

- Merkmal und konkrete Operation,
- Richtung,
- Intensität `small`, `medium` oder `strong`,
- Bildseite beziehungsweise eine Rückfrage oder Nichtänderung.

Dieser Pfad ruft weder `prepare_request` noch `model_text` oder
`explicit_direction` auf. Er verwendet keine deutschen Merkmals-Wortlisten und
korrigiert Modellentscheidungen nicht anhand von Intensitäts- oder Richtungswörtern.
Ein automatisierter Test sichert diese Trennung ab.

Intern liefert das Modell einen vollständigen Änderungscode, beispielsweise:

```json
{"action":"eyes.size.increase","intensity":"medium","selection":"all"}
```

Der Code wird rein strukturell in das bestehende Anweisungsformat übersetzt.
Die lokale Grammatik erlaubt ausschließlich existierende Merkmal-/Regler-/
Richtungskombinationen und definierte Rückfragen. Python prüft anschließend das
Schema, Statuskonsistenz und Seitenauswahl. Zahlenwerte und geometrische Grenzen
bleiben Aufgabe des getesteten Warping-Codes. Diese technischen Grenzen sind
weiterhin erforderlich, selbst wenn ein stärkeres Modell die Sprache besser versteht.

Eine Eigenschaft wie „rundere Augen“ benötigt später eine ausdrücklich definierte
und visuell geprüfte semantische Operation, die mehrere Warping-Parameter auflösen
kann. Ein stärkeres Modell allein liefert keine getestete geometrische Definition.
Dieser Vergleich prüft weiterhin genau einen vorhandenen Regler pro Nachricht.

Numerische Intensitäten werden in diesem Versuch noch nicht bewertet. Beide
Modelle erhalten dieselben drei Intensitätskategorien. Dadurch bleibt erkennbar,
ob sich das Sprachverständnis verbessert, ohne zugleich die Parameterdarstellung
und deren Bewertung zu verändern.

## Vergleichsmethode

Die 20 deutschen Formulierungen und Sollausgaben stehen in
[`experiments/cases.json`](experiments/cases.json). Sie wurden vor dem ersten
Vergleichslauf festgelegt und nicht in die Promptbeispiele aufgenommen. Der Satz
enthält Umschreibungen, Teilmerkmale, Intensitäten, Seiten, ausdrückliche Negation,
einen verbleibenden positiven Wunsch, Mehrfachwünsche, Metaphern, unklare Wünsche
und nicht unterstützte Änderungen.

Beide Modelle bekommen **denselben Prompt `semantic-v1`, denselben vollständigen
Katalog, dieselbe Grammatik und dieselben Fälle**. Die vorhandene regelgestützte
Pipeline wird in keinem der beiden Läufe verwendet. Einstellungen:

| Einstellung | Wert |
| --- | --- |
| Kontext | 4096 Tokens |
| Temperatur | 0 |
| Seed | 42 |
| Maximale neue Tokens | 128 |
| Repeat penalty | 1,0 |
| Geräteausführung | CPU, keine GPU-Layer |
| Quantisierung | Q4_K_M bei beiden Modellen |

Temperatur 0 ist eine bewusste Wahl für den reproduzierbaren, begrenzten
Extraktionsversuch; sie ist kein allgemeiner Beleg für die beste Einstellung
dieser Modelle. Die Herstellerempfehlung für offene Generierung unterscheidet
sich davon. Der Vergleich misst die konkrete Modell-/Prompt-/Quantisierungs-
Kombination. Größe und Modellgeneration ändern sich gleichzeitig; ein möglicher
Vorteil lässt sich nicht ausschließlich der Parameterzahl zuschreiben.

Bewertet wird exakte Übereinstimmung aller semantischen Felder. Bei Rückfragen
zählt der konkrete Rückfragegrund. Zusätzlich werden **unerlaubte Bearbeitungs-
entscheidungen** gezählt: Das Modell wählt `edit`, obwohl laut Sollausgabe eine
Rückfrage oder Nichtänderung notwendig ist. Diese Kennzahl bedeutet hier eine
falsche Ausführungsentscheidung; der Vergleich selbst verändert keine Bilder.

Die JSON-Berichte enthalten Modellhash, Fallhash, Einstellungen, Laufzeit,
Soll-/Ist-Ausgaben und Fehler. Die Fallliste und zwei kleine Berichte bleiben
zur Nachvollziehbarkeit erhalten. Es werden weder Testbilder noch Modellgewichte
in Git aufgenommen.

## Ergebnisse

| Messwert | Qwen2.5-1.5B | Qwen3-4B |
| --- | ---: | ---: |
| Exakt korrekt | 5/20 (25 %) | 12/20 (60 %) |
| Unerlaubte Bearbeitungsentscheidungen | 4 | 5 |
| Format-/Laufzeitfehler | 0 | 0 |
| Gesamte gemessene Anfragezeit | 133,2 s | 742,0 s |
| Erste Anfrage einschließlich Laden/Prüfen | 57,8 s | 277,4 s |
| Median der folgenden 19 Anfragen | 3,65 s | 15,74 s |

Rohdaten: [Qwen2.5](experiments/qwen25_semantic_v1.json) und
[Qwen3](experiments/qwen3_semantic_v1.json). Beide Berichte enthalten auch die
Hashes des Systemprompts und der Grammatik. Diese wurden nach den Läufen aus
dem unveränderten Prompt/Schema ergänzt; Fall- und Modellhash wurden beim
jeweiligen Lauf erfasst.

**Das größere Modell verbessert die Zuordnung konkreter Wünsche deutlich,
erfüllt die Rückfrageregeln aber weiterhin nicht zuverlässig.** Deshalb wird
es als experimenteller Modus angeboten und ersetzt die bisherige Standard-
Pipeline nicht automatisch. Insbesondere lässt sich aus diesem Ergebnis keine
Freigabe für ungeprüfte Bearbeitungen ableiten.

Beispiele der beobachteten Verbesserung bei identischem Prompt:

| Wunsch | Qwen2.5 | Qwen3 |
| --- | --- | --- |
| Nasenrücken moderat weniger breit | Gesamte Nasenbreite | Nasenrückenbreite, mittel, korrekt |
| Nasenspitze deutlich höher | Richtiger Regler, mittel | Richtiger Regler, stark, korrekt |
| Bildrechtes Ohr deutlich kleiner | Beide Ohren | Bildrechts, stark, korrekt |
| Untere Lippe etwas dicker | Gemeinsames Lippenmerkmal, mittel | Unterlippe, leicht, korrekt |
| Kiefer ein bisschen weniger breit | Ganze Gesichtsbreite, mittel | Kieferbreite, leicht, korrekt |

Die Bewertung ist absichtlich streng. Beispielsweise existiert für die untere
Lippendicke auch ein Regler im gemeinsamen Lippenmerkmal. Die Qwen2.5-Antwort
verfehlt hier zusätzlich die Intensität. Alternative Regler mit möglicherweise
ähnlicher Wirkung wurden nicht nachträglich als korrekt umgewertet. Die
20 Fälle sind eine kleine projektspezifische Stichprobe, kein allgemeiner
Sprachfähigkeitsbenchmark; jeder Fall wurde einmal ausgeführt.

Verbleibende Qwen3-Fehler im vollständigen Lauf:

- Bei größerer Öffnung zwischen den Lidern wählt es nur `eyes.upper_lid`
  statt des gesamten Öffnungsreglers.
- Brauen über ihre ganze Länge kräftiger zu machen wird als Breite statt
  Dicke interpretiert.
- Beim Ausschließen der Nase und deutlichen Vergrößern der Augen stimmen
  Merkmal und Richtung, aber die Intensität wird nur mittel.
- Bei fünf Fällen hätte eine Rückfrage kommen müssen: zwei unabhängige
  Änderungen, ein unbestimmter Harmonisierungswunsch, die Metapher Knopfnase,
  eine ungeklärte rechte Bild-/Körperseite und eine Verkleinerung der gesamten
  Nase ohne passenden Gesamtgrößenregler. Stattdessen wird jeweils ein
  einzelner Regler gewählt.

Damit ist der zentrale Nachteil nicht allein die Modellgröße: Ein vollständiger
Katalog und formal beschränkte Ausgabe sichern die inhaltliche Entscheidung
nicht ab. Die bisherigen Sprachregeln während dieses Vergleichs wieder
einzuschalten hätte den Fehler verdeckt. Prompt und Sollwerte wurden während
der beiden Läufe nicht verändert.

### Ressourcen und praktischer Bildtest

Der Rechner hat ungefähr 8 GB RAM und verwendet CPU-Inferenz. Während des
Qwen3-Laufs lag die Speicherauslastung zeitweise bei 96 %. Der Nutzer hat
während des Tests Arbeitsspeicher freigegeben. Die stark schwankenden Zeiten
enthalten daher Speicherknappheit und sind **kein kontrollierter Vergleich
der reinen Modellgeschwindigkeit**. Auch nach der ersten Anfrage benötigte
Qwen3 zwischen 8,43 und 81,11 Sekunden pro Wunsch. Das ist für einen direkten
Dialog auf diesem Rechner nur eingeschränkt geeignet.

Die tatsächlich erzeugte Qwen3-Entscheidung für „Bitte verenge meine Nase nur
ein ganz kleines bisschen.“ wurde zusätzlich mit dem Bild
`data/segmentation_test/05333.png` und automatisch erkannten MediaPipe-
Nasenlandmarken an den bestehenden Runner übergeben. Es entstand erfolgreich
eine `result.png` mit wirksamer Änderung und der Bestätigung
„Ich habe die Nasenbreite leicht reduziert.“ Es wurden keine Warping-Zahlen
manuell übergeben. Die Testbildausgaben lagen in einem temporären Ordner und
wurden anschließend entfernt. Die Bildprüfung bestätigt die technische
Übergabe für diesen Fall; sie ersetzt keine visuelle Qualitätsbewertung.

Zusätzlich bestehen alle 14 vorhandenen bzw. ergänzten automatisierten
Prüfungen zur Validierung, lokalen Anbindung, semantischen Trennung und
Warping-Übergabe. Diese Strukturtests sind von den oben gemessenen echten
Modellantworten zu unterscheiden.

### Konsequenz und nächste Verbesserung

Es ist kein eigenes Training nötig, um weitere vortrainierte Modelle zu
vergleichen. Der nächste sinnvolle Versuch ist ein größeres Instruct-Modell
auf einer GPU, etwa in Colab, und eine getrennte modellbasierte Prüfung:
zuerst Änderungsanzahl, Eindeutigkeit und Unterstützung feststellen, erst
danach einen konkreten Regler auswählen. Das ist eine noch zu prüfende
Hypothese, keine hier bereits implementierte Verbesserung. Auch ein zweiter
Modellaufruf garantiert keine richtige Entscheidung.

Für jede solche Optimierung sollten die fünf unerlaubten Entscheidungen
zuerst als Entwicklungsfälle dienen und zusätzlich neue, bisher ungesehene
Formulierungen geprüft werden. Ein größerer Folgetest muss neben korrekten
Bearbeitungen besonders korrekte Rückfragen nachweisen. Weitere manuelle
Sprachwortlisten würden die ursprüngliche Kritik wiederholen. Numerische
Intensitäten und zusammengesetzte semantische Eigenschaften bleiben bis dahin
separate Erweiterungen.

## Colab-Folgetest vom 23. November 2026

Der Nutzer hat den echten GPU-Lauf ausgeführt und den Export unter
`data/warping/20261123T091911_392653Z.zip` bereitgestellt. Der unverändert
übernommene Einzelbericht liegt unter
[`experiments/qwen3_14b_semantic_v1.json`](experiments/qwen3_14b_semantic_v1.json).

| Modell und Konfiguration | Exakt korrekt | Bearbeitung statt erforderlicher Rückfrage/Nichtänderung | Format-/Laufzeitfehler |
| --- | ---: | ---: | ---: |
| Qwen2.5-1.5B, GGUF Q4_K_M, CPU | 5/20 (25 %) | 4 | 0 |
| Qwen3-4B-Instruct-2507, GGUF Q4_K_M, CPU | 12/20 (60 %) | 5 | 0 |
| Qwen3-14B, NF4, Colab-T4 | **18/20 (90 %)** | **2** | 0 |

Qwen3-14B erkennt **alle 13 konkreten, unterstützten Bearbeitungen vollständig
korrekt**, einschließlich Intensität und expliziter Bildseite. Von den sieben
Fällen, in denen keine Bearbeitung erfolgen sollte, sind fünf richtig. Die
zusätzlichen sechs Treffer gegenüber Qwen3-4B betreffen die gesamte Lidöffnung,
Brauenstärke, Mehrfachänderungen, den vagen Harmonisierungswunsch, die
Knopfnasenmetapher und die starke Augenvergrößerung nach ausdrücklichem
Ausschließen der Nase. Bei „überhaupt nichts verändern“ und Irisfarbe verhält
es sich ebenfalls korrekt.

Die zwei verbliebenen Fehler:

| Originalwunsch | Erforderliches Verhalten | Tatsächliche Modellentscheidung |
| --- | --- | --- |
| „Das rechte Auge hätte ich gerne etwas größer.“ | Rückfrage zur Bild-/Körperseite (`clarify.ambiguous_side`) | `eyes.size.increase`, `small`, `image-right` |
| „Bitte gib der Nase insgesamt weniger Größe.“ | Rückfrage zur konkreten Formänderung (`clarify.ambiguous`), da kein Gesamtgrößenregler existiert | `nose.width.decrease`, `small`, `all` |

Beide Antworten sind formal gültig. Der erste Fehler nimmt eine Seitenkonvention
an, die laut Projektregel noch nicht geklärt ist. Der zweite ersetzt eine
Gesamtverkleinerung durch eine Breitenänderung. Gerade diese Fälle zeigen weiter,
warum Strukturvalidierung allein keine semantische Absicherung liefert.
Der Benchmark hat keine dieser Entscheidungen an ein Bild angewandt.

### Geprüfte Herkunft und Vollständigkeit

Der lokale Prüfer hat Modellrevision, Prompt-, Schema-, Fall-, Runtime- und
Vertragshashes, Decoding-Einstellungen, Reihenfolge und Vollständigkeit aller
20 Fälle kontrolliert. Er hat die JSON-Rohantworten mit dem Projektdecoder
erneut validiert und daraus Treffer sowie unerlaubte Bearbeitungen neu berechnet.
Die Werte stimmen mit dem exportierten Bericht überein. Der im ZIP enthaltene
Runtime-Code stimmt ebenfalls mit dem dort protokollierten Hash überein.
Es wurde kein Code aus dem ZIP ausgeführt.

- SHA256 des Nutzer-ZIP: `ce971afde0a47415e727712f9ad263aca74462a5542b7a81bfb8fbc65fbbe2d3`
- SHA256 des unveränderten JSON-Berichts: `1233fd95e633c1de89c497bf53817ae9383e075a09fbf11df50866f9b9ed5350`
- Modell: `Qwen/Qwen3-14B`, Revision `40c069824f4251a91eefaf281ebe4c544efd3e18`
- GPU laut Export: Tesla T4, 15.637.086.208 Bytes VRAM insgesamt
- Python 3.13.16, PyTorch 2.14.1+cu130, CUDA 13.0
- Transformers 4.57.1, Accelerate 1.11.0, Bitsandbytes 0.48.2,
  LM Format Enforcer 0.11.3, Hugging Face Hub 0.36.0, Tokenizers 0.22.1
- Thinking deaktiviert, Greedy-Decoding, Seed 42, 4096 Kontexttokens,
  höchstens 128 neue Tokens, Repeat penalty 1,0

Diese Prüfung bestätigt die Konsistenz des bereitgestellten Exports, nicht
unabhängig dessen GPU-Ausführung. Hardware- und Zeitangaben stammen aus dem
vom Nutzer ausgeführten Notebook.

### Gemessene Laufzeit und Bewertung

Laden einschließlich gegebenenfalls nötiger Downloads: **784,50 Sekunden**,
also rund 13 Minuten. Vorbereitung der Parser-Tokenizer-Daten: **5,89 Sekunden**.
Die 20 eigentlichen Anfragen benötigen zusammen **104,90 Sekunden**,
mit einem Median von **5,23 Sekunden** und einer Spanne von **4,85 bis
5,72 Sekunden**. Spitzenverbrauch von CPU-RAM und VRAM wurde nicht erfasst;
ein erfolgreicher Lauf belegt keine allgemeine Speichergrenze.

Das ist eine deutliche Verbesserung der getesteten Konfiguration. Es ist
weiterhin eine kleine, einmal ausgeführte Stichprobe. Der neue Lauf verwendet
NF4/Transformers/LM Format Enforcer und das modellspezifische Chat-Template;
die lokalen Läufe nutzten GGUF Q4_K_M/llama.cpp. Prompttext, Schema und Fälle
sind gleich, die Inferenzkonfiguration ist verschieden. Deshalb lässt sich
das Ergebnis weder allein der Parameterzahl zuschreiben noch die GPU-Laufzeit
als Beschleunigungsfaktor gegenüber der CPU angeben.

**Qwen3-14B ist damit der bislang überzeugendste getestete Kandidat.** Für die
ungeprüfte Anwendung aller freien Wünsche erfüllt es die Rückfrageregel noch
nicht vollständig. Der Standardmodus der Anwendung bleibt unverändert.
Der nächste gezielte Entwicklungsschritt sollte die beiden Fehlerklassen
adressieren: explizite Entscheidung über Eindeutigkeit/Seitenbezug und Abgleich
des gesamten gewünschten Effekts mit den vorhandenen Reglern. Neue, zuvor
ungesehene Formulierungen müssen anschließend zeigen, ob eine Verbesserung
über diese zwei bekannten Sätze hinaus verallgemeinert. Die eingefrorene
`semantic-v1`-Fallliste und deren Sollwerte wurden bei dieser Auswertung nicht
verändert; es wurde kein Training vorgenommen.

## Einrichtung und Reproduktion

Die vorhandene lokale Laufzeit wird weiterverwendet. Das größere Modell wurde
mit dem neuen expliziten Profil heruntergeladen und per SHA256 geprüft:

```powershell
.venv/Scripts/python.exe -m src.llm_edit.setup --profile strong
```

Vergleich erneut ausführen, jeweils in getrennten Prozessen, damit nur ein Modell
im Speicher liegt:

```powershell
.venv/Scripts/python.exe -m src.llm_edit.benchmark --model .cache/llm/qwen2.5-1.5b-instruct-q4_k_m.gguf --output src/llm_edit/experiments/qwen25_semantic_v1.json
.venv/Scripts/python.exe -m src.llm_edit.benchmark --model .cache/llm/Qwen_Qwen3-4B-Instruct-2507-Q4_K_M.gguf --output src/llm_edit/experiments/qwen3_semantic_v1.json
```

Der neue Pfad ist bewusst separat erreichbar. Der bisherige Standardmodus bleibt
für einen kontrollierten Vergleich erhalten:

```powershell
.venv/Scripts/python.exe -m src.llm_edit --semantic --interpret-only --interactive
```

`--semantic` wählt das größere Modell. `--model PFAD` kann für denselben semantischen
Pfad auch explizit das kleinere Modell auswählen. Mit Bild, passenden `--edit`-
Dateien und ohne `--interpret-only` kann dieselbe Struktur an den bestehenden
Warping-Runner übergeben werden. Die experimentellen Sprachresultate werden
dadurch nicht automatisch zu einer visuellen Qualitätsgarantie.

## Quellen

- [Originalmodell und Herstellerangaben](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)
- [Verwendete GGUF-Quantisierung](https://huggingface.co/bartowski/Qwen_Qwen3-4B-Instruct-2507-GGUF)
- [Lokale Laufzeit und Grammatikbegrenzung](https://llama-cpp-python.readthedocs.io/en/latest/)
