# Prüfung des Qwen-Laufs vom 17.12.2026

Der Lauf belegt keine schlechte Sprachleistung von Qwen3-14B: Das Modell hat wegen CUDA-Speichermangel keine einzige Antwort geliefert. Die bisherige Darstellung als 0/116 hat einen technischen Abbruch als Qualitätsmessung erscheinen lassen. Bei Qwen3-4B dominiert dagegen ein Widerspruch zwischen Ausgabegrammatik und strenger Validierung.

## Geprüfte Daten

- Original: [qwen-20261217T094829457791Z.zip](../qwen_stuff/qwen-20261217T094829457791Z.zip). Das Original bleibt unverändert.
- SHA-256: `365cd23775ba5046e046037e07900fb6dfa4ed0e5c04aa98c7a6654009d12289`.
- Eingefrorener Quellstand: `b15f2ee999b9f2d903bcdc2a4dfff915abaa9f4217e157f73d9e5e951f2a288c`.
- 116 Fallinstanzen je Modell: 74 + 20 + 22, davon 104 bekannte Regressionsfälle und zwölf Entwicklungsfälle. Zusätzlich fünf vorgeschaltete Kontrollen.
- `face-actions-v1.5`, Projekt-Systemprompt mit 15.668 Zeichen, JSON-Grammatik und strenger Projektvalidator; Kontextlimit 8192, Ausgabelimit 384 Tokens, Greedy, Thinking aus, NF4 mit FP16-Rechnung, Tesla T4.

Der Test lief innerhalb dieses Sprachvertrags. Er prüft jeweils die erste Modellantwort und verwendet nicht die zusätzlichen Kontextprüfungen und Wiederholungsversuche der Benutzeroberfläche.

## Tatsächliches Ergebnis

| Modell | Exakt korrekt | Gültig, aber inhaltlich falsch | Ungültige Antworten | CUDA-Abbrüche ohne Antwort |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5-1.5B-Instruct | 1/116 | 23 | 92 | 0 |
| Qwen3-4B-Instruct-2507 | 11/116 | 11 | 94 | 0 |
| Qwen3-14B | nicht messbar | 0 | 0 | 116 |

Bei Qwen3-14B scheiterten auch alle fünf Kontrollen. Beispiel aus L01: `CUDA out of memory. Tried to allocate 2.34 GiB`, insgesamt 14,56 GiB GPU-Speicher, zu diesem Zeitpunkt nur 997,81 MiB frei. Kein Fall enthält eine Rohantwort. Eine Rangfolge mit 14B als schlechtestem Sprachmodell ist daraus nicht ableitbar.

## Warum 4B trotz passender Werkzeugaufträge so schlecht erscheint

Alle 94 ungültigen 4B-Antworten scheitern an der Rahmenprüfung für Bearbeitungen. Beispiel L01, „Die Nase breiter“:

```json
{
  "status": "edit",
  "action": {
    "tool": "warp", "region": "nose", "operation": "width",
    "direction": "increase", "intensity": "small",
    "selection": "all", "reference": "current"
  },
  "reason": "no_change",
  "question": null,
  "schema_version": 1
}
```

`action` entspricht hier exakt der Sollantwort. Der Rahmen widerspricht sich: Bei einer Bearbeitung müssen `reason` und `question` beide `null` sein. Die alte Grammatik erlaubte diese Felder unabhängig voneinander; der strengere Validator verwarf sie anschließend korrekt.

In **60 zusätzlichen 4B-Fällen** sind sämtliche Werkzeugparameter exakt passend, der Rahmen jedoch ungültig. Bei 1.5B betrifft das einen weiteren Fall (L41); dort steht zusätzlich eine Rückfrage im Bearbeitungsrahmen. Diese Fälle werden nicht nachträglich zu korrekten Gesamtantworten erklärt. Die originalen strengen Trefferzahlen bleiben 11 bzw. 1. Die Diagnose zeigt, dass die geringe 4B-Gesamtquote nicht allein durch falsch gewählte Werkzeuge erklärt wird.

Die kleineren Modelle beendeten ihre Antworten regulär mit EOS. Ein abgeschnittenes Ergebnis durch das Ausgabelimit ist hier nicht die Ursache.

## Zielentscheidung und gültigen Gesamtauftrag getrennt bewerten

Die Rohantworten belegen bei vielen verworfenen Fällen eine passende strukturierte Interpretation. Die strenge Gesamtquote allein beschreibt das unzureichend. Deshalb gibt es ergänzend eine getrennte Auswertung der unveränderten Rohantworten:

| Modell | Strukturierte Zielentscheidung passend | Vollständig gültig und korrekt |
| --- | ---: | ---: |
| Qwen2.5-1.5B-Instruct | 4/116 (3,45 %) | 1/116 (0,86 %) |
| Qwen3-4B-Instruct-2507 | 71/116 (61,21 %) | 11/116 (9,48 %) |
| Qwen3-14B | nicht messbar | nicht messbar |

Bei Qwen3-4B enthalten **60 von 92 Bearbeitungswünschen (65,22 %)** den exakt erwarteten Werkzeugauftrag. Alle Parameter müssen passen, einschließlich Intensität und Seite. Hinzu kommen elf von 24 passenden Nichtbearbeitungsentscheidungen. Die elf strengen Treffer sind in diesem Lauf ausschließlich Nichtbearbeitungsentscheidungen; sämtliche 60 passenden Bearbeitungsaufträge scheitern am Rahmen. Die Aussage „nur elf Wünsche richtig interpretiert“ wäre damit falsch.

Definition der zusätzlichen Kennzahl: Bei Bearbeitungen werden `status="edit"` und das vollständige `action`-Objekt mit der Sollentscheidung verglichen. Bei Nichtbearbeitungen müssen Status, Grund und `action=null` passen. Die weiteren Rahmenfelder und der genaue Inhalt einer Rückfrage werden durch diese zusätzliche Kennzahl nicht bewertet. Sie beschreibt die strukturierte Zielentscheidung und ist kein Nachweis vollständigen Sprachverständnisses oder direkter Ausführbarkeit. Gerade bei 1.5B können trotz passender Status-/Grundwerte unsinnige zusätzliche Fragen stehen.

Die strenge Gesamtbewertung bleibt daneben unverändert. Es werden keine Aufträge repariert oder ausgeführt und keine neuen Modellantworten erzeugt. Tabelle und Einzelbelege: [CSV-Tabelle](qwen-audit-20261217/interpretation-vs-contract.csv), [Fallweise Prüfung](qwen-audit-20261217/interpretation-cases.csv), [Methode und Herkunft](qwen-audit-20261217/interpretation-vs-contract.json).

## Vergleich mit dem früheren erfolgreichen 14B-Lauf

[face_actions_20261207T131213_563824Z.json](../../data/face_actions_20261207T131213_563824Z.json) enthält 19/20 korrekte Antworten mit `face-actions-v1.1`. Die gespeicherten Rohantworten bestehen auch die heutige strenge Prüfung mit 19/20. Dieser frühere Lauf belegt erfolgreiche 14B-Inferenz, ist aber keine Messung der jetzigen 116 Fälle.

Der frühere Prompt benötigte etwa 2.670 Eingabetokens. Im neuen ZIP benötigen 1.5B und 4B etwa 3.956–4.043 Tokens; 14B zeichnet diese Zahl im alten Ausnahmeweg nicht auf. Zudem änderte sich die Laufzeit von Torch 2.14.1/CUDA 13.0 auf Torch 2.11.0/CUDA 12.8. Modellrevision, Quantisierung und Größenordnung des Speicherverbrauchs direkt nach dem Laden sind gleich geblieben.

**Technische Erklärung als Hypothese:** Transformers 4.57.1 aktiviert bei passenden Bedingungen GQA in SDPA. Torch 2.11 unterstützt GQA für Flash- und Math-Attention, nicht für den speichersparenden Efficient-Kernel. Im Math-Kernel werden FP16-Zwischenergebnisse in FP32 gehalten. Ein quadratischer Aufmerksamkeitstensor mit 40 Köpfen und ungefähr 4.000 Tokens passt zur protokollierten Zusatzallokation von rund 2,34 GiB. Ein solcher Fallback kann den neuen langen Prompt auf der T4 sprengen. Das ursprüngliche ZIP speichert keinen Inferenz-Stacktrace; der tatsächlich gewählte Kernel lässt sich daraus nicht nachträglich beweisen. Der CUDA-Speicherfehler selbst ist eindeutig belegt.

Primärquellen: [PyTorch 2.11 SDPA](https://docs.pytorch.org/docs/2.11/generated/torch.nn.functional.scaled_dot_product_attention.html), [Transformers 4.57.1 SDPA-Implementierung](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/integrations/sdpa_attention.py), [Attention- und Maskenregistrierung](https://huggingface.co/docs/transformers/v4.57.1/en/attention_interface).

## Anpassungen für den nächsten Lauf

1. Technische Abbrüche ohne Antwort werden als fehlende Messungen dargestellt. Eine vollständige Erfolgsquote bleibt leer. Die Rohdaten bleiben erhalten.
2. Der erste CUDA-Speicherfehler oder fehlende Attention-Kernel stoppt das betreffende Modell. Ungültige Modellantworten zählen weiterhin als Fehler und verhindern den vollständigen Sprachtest nicht. Andere Modellprofile laufen weiter.
3. `sdpa_explicit_kv_v1` wiederholt die KV-Köpfe ausdrücklich und verwendet auf CUDA ausschließlich speichersparende Attention-Kernel. Der vollständige Prompt bleibt erhalten. Ein kleiner Kerneltest läuft vor dem Gewichtsdownload; fehlende Unterstützung wird sichtbar, statt auf den großen Math-Pfad zurückzufallen.
4. `coherent-envelope-v1` erzwingt die schon zuvor vom Validator verlangten Kombinationen aus Status, Auftrag, Grund und Frage. Alle Modelle erhalten dieselbe Grammatik. Kein Wunschtext wählt per Wortregel einen Auftrag aus; keine Rohantwort wird repariert. Sollantworten und strenge Bewertung bleiben gleich.
5. Inferenzfehler sichern künftig auch Stacktrace, Eingabetokenzahl und verfügbare Speichermetadaten. Grammatik und Attention werden als Versuchsbedingungen gespeichert.

Die korrigierte Darstellung des vorhandenen Laufs liegt unter [qwen-audit-20261217](qwen-audit-20261217/); sie enthält **keine neuen Modellantworten**. Die Änderungen an Grammatik und Attention benötigen einen neuen, getrennten Vergleichslauf und dürfen nicht nachträglich als verbesserte Modellquote ausgegeben werden.

## Ausführen und Grenzen

Das aktuelle [Qwen-Vergleichsnotebook](../notebooks/qwen_comparison_colab.ipynb) enthält die Änderungen. Ergebnisse bleiben auf Drive, Gewichte standardmäßig unter `/content/model-cache`. In einer noch vorhandenen Colab-VM nur die Python-Sitzung neu starten, die VM nicht löschen; so bleiben heruntergeladene Gewichte erhalten. Anschließend das aktualisierte Notebook mit allen Zellen ausführen.

Lokal geprüft: Rechengleichheit der Attention auf CPU, Causal-Maske und KV-Cache in einem kleinen echten Qwen3-Modell mit zufälligen Gewichten; tatsächlicher LM-Format-Enforcer akzeptiert alle 116 Sollentscheidungen und blockiert die beobachteten Rahmenwidersprüche; technische Abbrüche werden nach einem Versuch gestoppt und nicht zu 0-%-Qualität gemacht. Das sind Implementierungsprüfungen, keine neue Messung der Sprachleistung. Der vollständige lange GPU-Lauf auf einer T4 bleibt unbestätigt.
