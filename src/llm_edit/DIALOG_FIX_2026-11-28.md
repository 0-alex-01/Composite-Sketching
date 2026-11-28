# Dialogkorrektur vom 28. November 2026

**Historischer Stand v2:** Diese Schutzmaßnahmen reichten für das tatsächliche
Sprachverständnis nicht aus. Der nachfolgende Nutzerlauf und die aktuelle
Korrektur sind in [DIALOG_QUALITY_2026-11-28.md](DIALOG_QUALITY_2026-11-28.md)
beschrieben. Frühere technische Testergebnisse sind keine Qwen-Erfolgsquote.

## Nachgewiesener Fehler

Die lokalen Laufzeitprotokolle vom 28. November enthalten für „Die rechte
Unterlippenhälfte war etwas mehr offen“ und nach einem Reset für „Die Oberlippen
dicke ist deutlich dicker“ jeweils eine echte Qwen-Antwort
`clarify.ambiguous_side / question=side`. Das Zurücksetzen hatte den offenen
Wunsch tatsächlich gelöscht. Die Oberlippen-Rückfrage war daher ein neuer
Interpretationsfehler, kein bloß stehen gebliebenes UI-Element.

Auf „Bildrechts“ erzeugte das Modell außerdem die widersprüchliche Kombination
`action=clarify.ambiguous`, `question=side`. Der Decoder hat diese richtigerweise
abgewiesen, aber die bisher unabhängigen Feld-Enums erlaubten ihre Generierung.
Die bisherigen simulierten Tests prüften Übergaben und Bildverarbeitung, nicht
die tatsächliche Sprachqualität. Sie konnten diese Modellfehler nicht erkennen.

## Vorhaben und Begründung

1. **Zusammenhängende JSON-Varianten:** Bearbeitungen und die verschiedenen
   Rückfragen bekommen passende Schema-Zweige. Eine Achsenfrage kann dadurch
   nicht mit einer Seitenentscheidung vermischt werden.
2. **Explizite Zielbereiche als Schranke:** Eine ausdrücklich genannte Oberlippe
   erlaubt keine Augenbearbeitung und keine Frage nach dem zu bearbeitenden Auge.
   Diese Prüfung wählt keinen Formregler und keine Intensität; beides bleibt
   Aufgabe des LLM. Bei unbekannten Umschreibungen bleibt der Katalog verfügbar.
3. **Themenwechsel:** Ein neuer vollständiger Wunsch verwirft die alte offene
   Rückfrage. Kurze Slotantworten behalten nur den passenden offenen Wunsch.
4. **„Noch etwas mehr“:** Exakte, kurze Fortsetzungen verwenden die letzte
   erfolgreich validierte Anweisung mit derselben Region, Operation, Richtung
   und Bildseite. Ein kleiner weiterer Schritt benötigt keine neue Generierung.
   Ohne erfolgreiche Vorgängeränderung wird nichts ausgeführt. Diese Auflösung
   wird als Dialoglogik gekennzeichnet und nicht als LLM-Rohantwort ausgegeben.
5. **Unterstützung korrekt benennen:** Das rechte Unterlippenstück separat zu
   öffnen ist kein vorhandener Regler. Die Anwendung darf dafür weder Augen
   auswählen noch Lippenfülle als Öffnung ausgeben. Eine Nichtunterstützt-Meldung
   ist hier richtig; ein neuer Warping-Algorithmus gehört nicht in diesen Fix.
6. **Konkrete Regressionen und echte Modellprüfung:** Die gemeldeten Nachrichten,
   Themenwechsel, widersprüchliche Ausgaben und Fortsetzungen werden geprüft.
   Zusätzlich wird eine kleine Live-Prüfung für das Colab-Modell vorbereitet.

Die produktive Prompt-/Protokollversion wird erhöht. Alte Dienste sollen vor
einer Bearbeitung klar abgewiesen werden. Der eingefrorene `semantic-v1`-
Vergleich und seine früheren Ergebnisse werden nicht nachträglich verändert.

## Ergebnis und Prüfstand

Umgesetzt im gemeinsamen Dialogkern und in der Browseroberfläche:

- `schema_for_request` erzeugt vollständige `anyOf`-Varianten für gültige
  Bearbeitungen und Rückfragen. Auch ohne bekannten Zielbereich sind paarige
  und unpaarige Bearbeitungen getrennt: Eine Nase kann keine Auswahl
  `image-right` erhalten. Unpaarige Lippen können keine Seitenfrage auslösen.
- Explizite Merkmalsnamen begrenzen sowohl die erlaubten Aktionen als auch den
  Reglerkatalog im Systemprompt. `Oberlippen dicke` wird trotz Leerzeichen als
  Oberlippenbereich erkannt. Das LLM wählt weiterhin Operation, Richtung und
  Intensität. Unbekannte Umschreibungen erhalten den vollständigen Katalog.
- Der vollständige neue Wunsch löscht die offene Rückfrage schon **vor** der
  Inferenz und erhält keine alte erfolgreiche Anweisung als zusätzlichen
  Kontext. Reine Antworten wie `Vertikal` behalten dagegen den offenen Wunsch.
- Der Decoder prüft die Antwort nach der Generierung erneut gegen dasselbe
  anfragebezogene Schema. Ungültige Antworten werden abgewiesen, nicht still
  in vermeintlich richtige Bearbeitungen umgeschrieben.
- Der Browser übernimmt den aktualisierten Dialogzustand auch bei einem
  fehlgeschlagenen Auftrag. Dadurch bleiben keine alten Seitenbuttons stehen.
  Die tatsächliche abgewiesene Rohantwort ist im Inspector sichtbar.
- Dienst und Client prüfen `dialogue-v2-scoped-followups` und
  `face-dialogue-v2`. Ein altes Modellobjekt bekommt beim Wiederverwenden die
  aktuelle Interpreterklasse; bloßes Austauschen des Prompts wäre unzureichend.

### Bedeutung kurzer Fortsetzungen

`noch etwas mehr`, `noch ein bisschen mehr`, `mehr davon` und `noch etwas
stärker` führen die letzte erfolgreiche Region/Operation/Richtung/Bildseite
mit Intensität `small` weiter. `noch deutlich mehr` wählt `strong`.
`noch etwas weniger`, `schwächer` und `weniger stark` führen einen kleinen
Schritt in der Gegenrichtung aus. Das ist eine Annäherung, keine pixelgenaue
Rücknahme; dafür gibt es **Letzter Schritt zurück**.

Diese eng begrenzten Dialogoperatoren brauchen keine neue LLM-Inferenz. Ihre
Anweisung steht mit `source`/`resolution_source: dialogue_repeat` im Inspector,
Export und Diagnoseprotokoll. Ein neues Merkmalswort, eine Negation oder eine
andere Formulierung wird nicht von dieser Logik abgefangen und geht ans LLM.
Bei einer offenen Rückfrage wird ebenfalls nicht versehentlich das letzte
erfolgreiche Merkmal weiterbearbeitet. Nach Reset/Bildwechsel fehlt der Bezug:
`noch etwas mehr` fragt dann nach einer konkreten Änderung.

Jeder weitere Schritt arbeitet auf dem letzten Ergebnis, erkennt dessen
Landmarken neu und verwendet die vorhandenen begrenzten Intensitätswerte.
Ein fehlgeschlagener Schritt wird nicht als erfolgreiche Vorlage gespeichert.
Wiederholte Bildverformung kann Interpolationsverluste verursachen; für einen
sauberen Vergleich bleiben Original, Undo und einzelne Schrittdateien verfügbar.

### Tatsächlich geprüft

**67 automatisierte Tests bestanden:** Dialogzustand und konkrete
Fehlerszenarien, Export/Import, iterative echte Verformung, HTTP-Schnittstelle,
manuelle Wiederholung, UI-Notebook und bestehende LLM-Verträge. Die
Modellantworten dieser Tests sind ausdrücklich kontrolliert ersetzt.

Der **echte `lm-format-enforcer`-Parser 0.11.3** hat offline die neuen
Schema-Varianten durchlaufen. Er erlaubt die Oberlippendicken-Anweisung und
verweigert die beobachteten Lippen-/Seitenfehler, widersprüchliche Fragefelder,
eine Augenaktion beim Oberlippenwunsch und eine einseitige Nasenauswahl.
Das eingefrorene Colab-Vertragsmodul wurde zusätzlich tatsächlich geladen.
Mit dem vorhandenen Qwen3-14B-Tokenizer lag der verkürzte Prompt für die
betroffenen Zielbereiche ungefähr bei 1.300–1.450 Eingabetokens statt vorher
rund 2.400, innerhalb des unveränderten 4.096-Token-Kontexts.

Ein **Headless-Edge-Test mit `05333.png`, echtem MediaPipe und echtem Warping**
prüft Lippenwünsche, Themenwechsel, abgewiesene Modellantwort mit anschließend
entfernten Seitenbuttons, Rohantwortanzeige, weitere Nasenänderung ohne
Modellaufruf, unverändertes Upload-Original, Bildrechts-Antwort,
Achsenantwort, Undo/Reset und manuelle Wiederholung am richtigen Schrittbild.
Die LLM-Antworten sind auch hier kontrolliert ersetzt. Temporäre Skripte und
Screenshots bleiben ausschließlich im ignorierten Cache; keine zusätzliche
Anwendungsabhängigkeit und kein neuer Modell-Download.

**Kein neuer Live-Qwen3-14B-Erfolgsnachweis:** Die vorhandenen Laufzeitprotokolle
belegen den alten Modellfehler, nicht die Qualität dieses neuen Prompts. Lokal
waren etwa 95 % RAM belegt; deshalb wurde kein weiteres CPU-Modell geladen.
Der laufende alte Colab-Dienst erlaubt keinen Austausch seines Systemprompts
von hier aus. Das neu erzeugte `browser_llm_service.ipynb` führt stattdessen
vier kurze Prüfungen mit dem tatsächlich geladenen Modell aus und zeigt
Rohantworten, Sollwerte und die Zahl bestandener Fälle. Ergebnisse liegen in
`dialogue_check` im Notebook-Speicher, ohne Bildänderung oder erneutes Laden.
Ein dort angezeigter Fehler bleibt ein Fehler und wird nicht als Erfolg gezählt.

### Aktualisieren und manuell ausprobieren

1. Den laufenden lokalen Server mit `Strg+C` beenden und erneut mit
   `.venv/Scripts/python.exe -m src.browser_app` starten. Browserseite neu laden.
2. `notebooks/browser_app/browser_llm_service.ipynb` neu in Colab hochladen und
   ausführen. Bei bereits geladenem Projektcode aus einem älteren Bundle eine
   frische Laufzeit verwenden; eine solche Vermischung wird absichtlich
   abgewiesen. Kompatible Gewichte in derselben Quellumgebung werden weiterverwendet.
3. Die vier Modellprüfungen ansehen; neue Dienstadresse und Verbindungscode
   lokal eintragen. Bild auswählen.
4. `Das Auge deutlich größer` eingeben und statt einer Seitenantwort
   `Die Oberlippen dicke ist deutlich dicker` senden: Der neue Wunsch ersetzt
   die alte Frage. Anschließend `noch etwas mehr` testen.
5. `Zum Original` wählen und erneut `noch etwas mehr` senden: Es muss nach
   einer konkreten Änderung fragen. Eine neue vollständige Anfrage funktioniert
   anschließend ohne den alten Bezug.

Die separate Öffnung einer rechten Unterlippenhälfte bleibt fachlich
**nicht unterstützt**. Dafür wäre ein neuer geometrischer Regler mit eigenen
Tests erforderlich; eine falsche Seitenfrage oder eine andere Ersatzbearbeitung
ist keine zulässige Umsetzung.
