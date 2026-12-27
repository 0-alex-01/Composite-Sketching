# Iterativer Dialog und eindeutige Bildseiten

Stand: 28. November 2026. Dialogkern im Branch `llm`, Browserintegration im Branch `ui`.

Die aktuelle Korrektur des Sprachverständnisses und wiederholter Rückfragen steht
in [DIALOG_QUALITY_2026-11-28.md](DIALOG_QUALITY_2026-11-28.md).
Der Produktivvertrag heißt `dialogue-v3.2-capabilities`, das Laufzeitprotokoll
`face-dialogue-v3.2`. Hilfeanfragen und deren Zustandserhalt sind in
[ASSISTANCE.md](ASSISTANCE.md) erklärt. Der vorherige Fix ist historisch unter
[DIALOG_FIX_2026-11-28.md](DIALOG_FIX_2026-11-28.md) dokumentiert.

## Ursache des bisherigen Verhaltens

Der eingefrorene Vergleichsprompt `semantic-v1` verlangt bei gewöhnlichem
rechts/links eine Rückfrage. Die bisherige Demo ersetzte diese Regel durch eine
andere Konvention. Deutsche Formulierungen und wiederholte Rückfragen waren
nicht durch einen gemeinsamen produktiven Dialogvertrag abgesichert.
Zusätzlich waren Anfragen zustandslos: „bildrechts“ konnte deshalb den zuvor
gewünschten Eingriff nicht selbstständig vervollständigen.

`semantic-v1`, seine Sollwerte und Berichte bleiben als historischer Vergleich
erhalten. Der Produktivvertrag (ursprünglich `dialogue-v1-image-sides`)
liegt gemeinsam unter `dialogue.py` / `dialogue_payload.py`. Ein neues Modell
oder eigenes Training ist dafür nicht erforderlich.

## Dialogvertrag

Das Modell gibt fünf Felder aus:

```json
{
  "action": "eyes.size.increase",
  "intensity": "small",
  "selection": "image-right",
  "question": "none",
  "clarification": null
}
```

Der bestehende validierte Warping-Auftrag behält seine bisherige Struktur.
`question` steuert ausschließlich die Rückfrage, niemals einen zusätzlichen
Warping-Regler. Erlaubt sind `none`, `side`, `axis`, `change`, `single_change`,
`unsupported` und `metaphor`. Frage und Entscheidung müssen zusammenpassen:
Ein Edit mit `question=axis` wird beispielsweise abgelehnt. `clarification`
enthält bei einer Rückfrage deren konkreten Text, sonst `null`.

Der Kontext enthält nur die neue Nutzernachricht, die letzten vier offenen
Rückfragebeiträge und die letzte erfolgreiche Anweisung. Maximal 100 Nachrichten
werden für die Darstellung gehalten, nicht komplett ans Modell geschickt.
Einzeltexte sind auf 4.000, der Kontext auf 10.000 Zeichen begrenzt; der
bestehende Tokenkontext wird weiterhin vor der Inferenz geprüft. Nichts wird
unbemerkt abgeschnitten.

Beispiel:

1. „Das Auge deutlich größer“ → Frage nach der Bildseite, keine Bildänderung.
2. „Bildrechts“ → ursprünglicher Wunsch und Intensität bleiben im Kontext.
3. Nach erfolgreicher Bearbeitung wird der offene Wunsch geschlossen.
4. „Noch etwas größer“ → neue kleine Änderung desselben Merkmals am aktuellen Bild.

Neue vollständige Wünsche ersetzen den bisherigen Gesprächsthema-Kontext in
der Interpretation. Vage Wünsche bleiben Rückfragen. Ein abgebrochener oder
fehlgeschlagener Warping-Schritt wird nicht als erfolgreiche Änderung gespeichert.

## Bildseiten ohne stille JSON-Korrektur

Rechts/links beziehen sich auf die Bildansicht. Konkrete Objektseiten wie
„rechtes Auge“ und „bildrechtes Auge“ begrenzen bereits die JSON-Grammatik:
nur `image-right`, keine erneute `clarify.ambiguous_side`-Antwort. Die im Modell
generierte Rohantwort bleibt unverändert und wird erneut validiert.

Diese Normalisierung betrifft explizite Bildseiten und benannte Zielbereiche.
Sie wählt weder Operation noch Intensität aus und ersetzt keine Modellantwort
durch eine erfundene Bearbeitung. Bei „rechtes Auge nach links verschieben“
bleibt das Ziel bildrechts; „nach links“ ist die Bewegungsrichtung. Widersprüchliche
Seiten und ausdrücklich anatomische Sichtweisen werden nicht zwangszugeordnet.
Bei Folgeantworten wird eine einzelne Seite nur mit vorhandenem Kontext begrenzt.

## Iterative Bildreferenz und Zurücknehmen

`EditSession(..., dialogue=True, iterative=True)` führt neue Wünsche am aktuellen
Ergebnis aus. Das Upload-Original bleibt separat erhalten. Nach jeder Änderung
werden die Landmarken invalidiert und für den neuen Bildstand erneut ermittelt;
alte Punkte dürfen nicht mit einem anderen Bildfingerabdruck verwendet werden.

- `/undo`: letzten erfolgreichen Schritt ohne LLM-Aufruf zurücknehmen.
- `/reset`: zum Upload-Original zurückkehren und offenen Wunsch löschen.
- `/cancel`: ausschließlich den offenen Änderungswunsch löschen.

Eine neue Bildauswahl löscht offenen Wunsch und Bezug zur letzten Änderung.
Jeder Schritt speichert sein tatsächliches Eingabebild als `original.png`, das
Upload-Original zusätzlich als `uploaded_original.png`, sowie `dialogue.json`
und Kontext/Fingerabdruck in `llm_request.json`. Beim separaten Import wird ein
falscher Bearbeitungsstand abgewiesen.

Für bestehende unabhängige Vergleichstests bleiben die Konstruktoroptionen
standardmäßig ausgeschaltet. Browser-Textdialog und aktualisiertes interaktives
Notebook aktivieren beide Optionen ausdrücklich. Manuelle Reglertests werden
von der iterativen Textsitzung getrennt gehalten.

## Grenzen und Prüfnachweis

Der neue Prompt unterscheidet horizontale und vertikale Lippeneingriffe. Es gibt
derzeit keinen isolierten Oberlippen-Breitenregler. Eine horizontale Oberlippen-
Änderung darf daher nicht still durch die gesamte Mundbreite ersetzt werden.

Die Dialogkerntests prüfen Kontext/Antwort, Seitengrammatik, unveränderten
Benchmarkvertrag, widersprüchliche Fragen, echte wiederholte Verformung am
jeweiligen Vorgängerbild, neue Landmarken, Undo/Reset/Abbruch, Referenzbindung
beim Import sowie fehlgeschlagene Bearbeitung und Bildwechsel.
Der aktuelle Gesamtprüfstand steht im oben verlinkten Korrekturbericht.
Die Inferenz wird dabei kontrolliert ersetzt. Dies ist kein Nachweis einer
neuen Qwen3-14B-Erfolgsquote; der neue Prompt muss in Colab live geprüft werden.

Eine bereits geladene Modellinstanz wird in die aktuelle Interpreterklasse
übernommen: Modell, Tokenizer und Vokabulardaten bleiben dieselben Objekte,
Inferenzmethode und Grammatikvertrag werden aktualisiert. Nur `payload` an einer
alten Python-Instanz zu ersetzen würde ihre alte `interpret`-Methode behalten.
Der Dienst prüft deshalb sowohl Promptversion als auch Laufzeitprotokoll.
Der zusätzliche Test weist nach, dass diese Umstellung keinen zweiten Modell-
Ladevorgang startet. Eine einfache Produktivanfrage benötigte im ersten
Dialogprompt rund 2.400 Tokens; die aktuelle Bereichsbegrenzung verkürzt den
Katalog. Es gelten weiterhin 4.096 Tokens Kontext. Der tatsächliche
`lm-format-enforcer`-Parser wurde offline auf erlaubte/verbotene Seiten und die
JSON-Vertragsfelder geprüft. Auch das ersetzt keinen neuen GPU-Sprachqualitätstest.

```powershell
.venv/Scripts/python.exe -m unittest tests.test_dialogue tests.test_edit_demo tests.test_instruction_bridge tests.test_llm_edit tests.test_semantic_llm
.venv/Scripts/python.exe -m src.edit_demo.prepare_colab
```
