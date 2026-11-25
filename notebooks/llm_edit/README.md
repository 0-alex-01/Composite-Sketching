# Qwen3-14B in Google Colab vergleichen

Stand: 23. November 2026. **Der erste echte Colab-Lauf ist ausgewertet:
Qwen3-14B erreicht 18/20 korrekte Antworten und zwei Bearbeitungen trotz nötiger
Rückfrage.** Alle 13 konkreten unterstützten Bearbeitungen stimmen. Details,
Fehlbeispiele und geprüfte Herkunft stehen im
[Modellvergleich](../../src/llm_edit/MODELLVERGLEICH.md); der unveränderte
[Rohbericht](../../src/llm_edit/experiments/qwen3_14b_semantic_v1.json) bleibt erhalten.
Aus dieser Umgebung kann keine angemeldete Colab-Sitzung bedient werden.
Die folgenden Schritte beschreiben die erneute Ausführung in deiner Sitzung.

## Start

Für eigene Wünsche mit anschließendem lokalem Warping enthält das Notebook
die Zelle **„Eigene Änderung für lokales Warping exportieren“**. Sie verwendet
das geladene Modell weiter und lädt eine einzelne JSON-Anweisung herunter.
Anwendung und Bildausgabe: [Warping-Anbindung](../../src/llm_edit/WARPING_ANBINDUNG.md).
Bei bereits laufender Colab-Sitzung genügt das Übernehmen dieser Exportzelle;
ein erneuter Modelldownload oder Benchmark ist dafür nicht erforderlich.

1. [Google Colab öffnen](https://colab.research.google.com/), **Datei → Notebook
   hochladen** wählen und [qwen3_14b_warping.ipynb](qwen3_14b_warping.ipynb)
   aus diesem Ordner hochladen.
2. Unter **Laufzeit → Laufzeittyp ändern** eine GPU wählen. Ziel ist eine T4
   mit nominell 16 GB VRAM oder eine größere GPU. Verwende eine frische Sitzung,
   in der keine anderen Modelle geladen sind.
3. **Laufzeit → Alle ausführen** wählen. Abhängigkeiten werden installiert,
   das Modell geladen und die 20 Anfragen automatisch ausgewertet. Der erste
   Modelldownload umfasst ungefähr 30 GB; das Notebook prüft zunächst mindestens
   35 GiB freien Cache-Speicher. Die 4-Bit-Quantisierung findet beim Laden statt
   und verkleinert deshalb nicht diesen Download.
4. Das abschließend heruntergeladene ZIP enthält
   `qwen3_14b_semantic_v1.json`, `comparison.md`, `snapshot.json` und den
   verwendeten Runtime-Code. Die Tabelle erscheint auch direkt im Notebook.
   Falls der Browser den Download unterbindet, das ZIP links im Colab-Dateibereich
   herunterladen.
5. Für die Auswertung hier die JSON-Datei aus dem ZIP ins Projekt kopieren,
   beispielsweise nach `.cache/colab/qwen3_14b_semantic_v1.json`, und ihren Pfad
   mitteilen. Eine lokale Prüfung ist möglich mit:

```powershell
.venv/Scripts/python.exe -m src.llm_edit.review_colab --report .cache/colab/qwen3_14b_semantic_v1.json
```

Der Prüfer kontrolliert Prompt-/Schema-/Fall-/Runtime-Stand und berechnet die
Bewertung aus den gespeicherten Rohantworten erneut. Ein unvollständiger Lauf
wird nicht als vollständiger Vergleich angenommen. Das ist eine Konsistenzprüfung,
kein kryptografischer Nachweis, dass die GPU-Ausführung stattgefunden hat.

Es werden keine API-Schlüssel, Repository-Zugangsdaten, Gesichtsbilder oder
Google-Drive-Freigaben benötigt. Das Notebook verwendet keinen kostenpflichtigen
LLM-Dienst und aktiviert keinen Colab-Tarif. Colab stellt kostenlose Ressourcen
mit wechselnden Verfügbarkeiten und Grenzen bereit; eine T4 ist nicht garantiert.
Bei fehlender GPU oder zu wenig Speicher stoppt das Notebook mit einer Erklärung.
Es wechselt weder heimlich das Modell noch verkürzt es den Testsatz.

## Modellwahl und bisheriger Fehler

Der bisherige Nachteil war das fehlerhafte semantische Verständnis hinter
formal korrektem JSON. Die Python-Sprachregeln der älteren Anwendung verdeckten
einen Teil dieser Fehler. Im reinen Modellvergleich erreichte Qwen2.5-1.5B
5/20, Qwen3-4B 12/20 korrekte Antworten. Qwen3-4B entschied aber fünfmal auf
Bearbeitung, obwohl eine Rückfrage nötig war. Details stehen im
[bisherigen Modellvergleich](../../src/llm_edit/MODELLVERGLEICH.md).

Der neue Kandidat ist das offizielle **Qwen/Qwen3-14B**, also ein vortrainiertes
Modell mit 14,8 Milliarden Parametern. Es unterstützt einen ausdrücklich
abschaltbaren Thinking-Modus und mehrsprachige Instruktionen. Das begründet
den Kandidaten, beweist aber noch keine bessere Leistung bei dieser Aufgabe.
Es wird weder trainiert noch feinabgestimmt.

| Festlegung | Wert / Begründung |
| --- | --- |
| Modellrevision | `40c069824f4251a91eefaf281ebe4c544efd3e18`, beim Vorbereiten öffentlich abgerufen |
| Gewichte | Originales Qwen-Repository; `trust_remote_code=False` |
| Laufzeit | Transformers auf einer Colab-CUDA-GPU |
| Quantisierung | Bitsandbytes NF4, Double Quantization, FP16-Rechnung; soll den VRAM-Bedarf für eine T4 begrenzen |
| GPU-Ziel | Mindestens 14 GiB insgesamt und 12 GiB frei; keine Garantie gegen Lastspitzen |
| Thinking | `enable_thinking=False`, damit weiterhin eine kurze strukturierte Antwort verglichen wird |
| Kontext / Ausgabe | 4096 Tokens inklusive höchstens 128 neuer Tokens; zu lange Eingaben werden abgelehnt |
| Decoding | Greedy, Seed 42, Repeat penalty 1; bewusste Extraktionseinstellung, abweichend von allgemeinen Sampling-Empfehlungen |
| Strukturgrenze | LM Format Enforcer mit demselben JSON-Schema; danach derselbe Projekt-Decoder und Validator |
| Prompt / Fälle | Unverändertes `semantic-v1`, vollständiger 136-Regler-Katalog, ursprüngliche 20 Fälle |

Die Zuordnung von Text zu Region, Operation, Richtung, Stärke und Rückfrage bleibt
vollständig Aufgabe des Modells. Es gibt keine neuen deutschen Wortlisten,
nachträglichen Intensitätskorrekturen oder vorgegebenen Antworten pro Testfall.
Die drei Intensitäten bleiben an die bestehenden begrenzten Warping-Werte gebunden.

## Was dieser Vergleich aussagt

Erfasst werden exakte Treffer, Fehler und Bearbeitungen trotz erforderlicher
Rückfrage/Nichtänderung. Gerade die letzte Zahl muss sich verbessern. Eine
korrekte JSON-Struktur allein reicht nicht. Jede Rohantwort bleibt gespeichert;
der Bericht wird nach jeder Anfrage aktualisiert. Optionales freies Testen
erfolgt erst nach dem eingefrorenen Vergleich und verändert dessen Quote nicht.

Die alten Läufe nutzten llama.cpp/GGUF Q4_K_M auf CPU, der neue nutzt
Transformers/NF4 auf GPU. Außerdem unterscheiden sich Chat-Template und
Grammatikimplementierung. Prompttext und Schema sind gleich; Tokenfolgen und
Modellarithmetik sind es nicht. Unterschiede messen deshalb die jeweilige
gesamte Konfiguration. Modellgröße und Geschwindigkeit lassen sich nicht isoliert
vergleichen. Seed und Greedy-Decoding garantieren außerdem keine bitgenaue
Reproduzierbarkeit über unterschiedliche GPUs und Bibliotheksstände.

Die Pakete Transformers, Accelerate, Bitsandbytes, LM Format Enforcer,
Hugging Face Hub und Tokenizers sind festgelegt. Die vorhandene Colab-PyTorch-
Installation wird weiterverwendet, damit ihr CUDA-Stack erhalten bleibt. Tatsächliche
Paketversionen, GPU, CUDA, Ladezeit, Anfragezeiten und Chat-Template-Hash werden
im Ergebnis protokolliert. Ladezeit wird getrennt von den Anfragen gemessen.
Die einmalige Vorbereitung der Tokenizer-Daten für die Grammatik wird ebenfalls
separat erfasst. Diese unveränderlichen Daten werden wiederverwendet; für jede
Anfrage entsteht ein eigener Parserzustand.

Das Notebook bearbeitet keine Bilder. Erst nach Bewertung der Sprachresultate
kann die bestehende Warping-Anbindung erneut mit Bild und Landmarken geprüft
werden. Ein Modellwechsel im Standardmodus erfolgt hier nicht automatisch.
Für zusätzliche semantische Eigenschaften oder mehrere gekoppelte Regler müssen
weiterhin klar definierte, geometrisch geprüfte Operationen hinzukommen.

## Notebook neu erzeugen

```powershell
.venv/Scripts/python.exe -m src.llm_edit.prepare_colab
```

Der Generator prüft, ob die gespeicherten Baselines zu Prompt, Schema und
Testsatz passen. Er bettet alle notwendigen Daten und den Runtime-Code in ein
einzelnes Notebook ein. Der Decoder und Validator werden direkt aus dem
Projektquellcode übernommen. Es ist kein zusätzlicher ZIP-Upload in Colab nötig.
Für einen neuen Prompt muss ein eigener Vergleichsstand entstehen; der alte
Vergleich wird nicht still überschrieben.

## Tatsächlich lokal geprüft

- Alle Codezellen lassen sich kompilieren. Der eingebettete Snapshot startet
  ohne Import des Projektpakets und benötigt keinen Repository-Upload.
- Der kopierte Decoder und Validator liefern bei allen 40 gespeicherten
  Entscheidungen der bisherigen Läufe dieselben Ergebnisse wie der Projektcode.
- Mit simulierten Antworten wurden Trefferzählung, Fehlerzählung, unerlaubte
  Bearbeitungen, Rohantwort-Konsistenz, Ablehnung von Teilberichten,
  Snapshot-Prüfsummen und abweichenden Decoding-Einstellungen geprüft.
- Mit den echten Tokenizer-Dateien der festgelegten Qwen3-14B-Revision und
  LM Format Enforcer 0.11.3 sind alle 20 Soll-JSON-Antworten Token für Token
  zulässig und können regulär enden. Die Chat-Vorlage setzt den Thinking-Schalter
  korrekt um. Die Anfragen benötigen 1945 bis 1960 Eingabetokens und passen
  zusammen mit den 128 Ausgabetokens in das Kontextbudget.
- Alle 14 bestehenden automatisierten Tests für die lokale LLM-Anbindung,
  Validierung und Warping-Übergabe bestehen weiterhin.

Die zusätzlichen Prüfscripte waren temporär; es wurden keine künstlichen
Modellergebnisse als echte Qwen3-14B-Ergebnisse gespeichert. Für die
Tokenizer-Prüfung wurden nur kleine Tokenizer-Dateien und Parser-Abhängigkeiten
isoliert unter `.cache/` abgelegt. Die lokale Python-Projektumgebung wurde dafür
nicht verändert. Die lokale Tokenizer-Prüfung verwendete die bereits installierten
Transformers 4.57.6 und Tokenizers 0.22.2; Colab installiert die oben im Notebook
festgelegten Versionen 4.57.1 und 0.22.1.

**Inzwischen zusätzlich geprüft:** Der vom Nutzer ausgeführte T4-Lauf wurde
als ZIP bereitgestellt. Der lokale Prüfer bestätigt alle 20 Fälle, den
Vergleichsstand und die aus Rohantworten neu berechnete Bewertung: 18 Treffer,
zwei unerlaubte Bearbeitungsentscheidungen, keine Format-/Laufzeitfehler.
Der Median beträgt 5,23 Sekunden pro Anfrage; das Laden benötigte rund
13 Minuten. Spitzenverbrauch von RAM/VRAM und eine Bildbearbeitung mit dem
14B-Modell wurden in diesem Lauf nicht geprüft.

## Quellen

- [Qwen3-14B: Parameterzahl, Verwendung, Thinking-Schalter und Lizenz](https://huggingface.co/Qwen/Qwen3-14B)
- [Transformers: Bitsandbytes-Quantisierung und Hardware](https://huggingface.co/docs/transformers/quantization/bitsandbytes)
- [LM Format Enforcer: Transformers-Integration](https://github.com/noamgat/lm-format-enforcer)
- [Google Colab: Ressourcen und Einschränkungen](https://research.google.com/colaboratory/faq.html)
