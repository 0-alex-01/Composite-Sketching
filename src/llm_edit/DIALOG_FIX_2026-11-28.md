# Dialogkorrektur vom 28. November 2026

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

Wird während der Umsetzung um tatsächliche Änderungen, Ergebnisse und Grenzen
ergänzt. Eine bestandene Schema- oder Simulationprüfung wird nicht als bestandene
Qwen-Sprachqualitätsprüfung bezeichnet.
