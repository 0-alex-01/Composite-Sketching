# Sprachverständnis und beantwortete Rückfragen

## Nachgewiesener Stand

Die Nutzerprotokolle vom 28. November, 11:48–11:52 UTC, enthalten auch mit
`dialogue-v2-scoped-followups` weiterhin semantische Fehler. Die Rohantwort auf
„Die unterlippe ist deutlich dicker“ lautet `clarify.ambiguous / question=axis`.
Auf „Vertikal“ und „Horizontal“ gibt das Modell denselben Rückfragetyp aus.
Das JSON ist syntaktisch korrekt. Die Oberfläche zeigt die Modellentscheidung
korrekt an; bei einer Rückfrage wird bewusst kein Warping ausgeführt.

„Das rechte Auge war höher“ führt ebenfalls zu `clarify.ambiguous`, obwohl
`eyes.shift_y.decrease` die gewünschte höhere Bildposition abbilden kann.
„Der Nasenrücken ist schmaler“ wird dagegen korrekt als `bridge_width.decrease`
übersetzt. Eine grundsätzlich defekte JSON-Übertragung erklärt den Verlauf daher
nicht. Der vorherige Fix hat unpassende Ausgaben eingeschränkt, aber kein
hinreichendes Sprachverständnis nachgewiesen. Simulierte Modellantworten testen
Schnittstellen, nicht die Interpretationsqualität des echten Qwen3-14B.

## Ursachen und Grenzen der Diagnose

Zwei konkrete Implementierungsschwächen sind nachgewiesen:

1. Auch nach einer expliziten Achsenantwort durfte die Grammatik erneut
   `question=axis` erzeugen. Der Prompt verbot die Wiederholung lediglich verbal.
2. Die Fragenanzeige bestand aus festen Texten. `question=change` wurde immer
   pauschal als fehlendes Merkmal/fehlende Änderung ausgegeben, selbst wenn nur
   ein Teilaspekt unklar war. Die Achsenfrage unterstellte außerdem „dünner“,
   obwohl der Wunsch „dicker“ lautete.

Daneben gab es eine unnötige Interpretationshürde: Das Modell erhielt den
gesamten Dialogkontext als einzelnes JSON-Objekt in einer Nutzernachricht,
einschließlich vergangener `question=axis`-Einträge. Der neue Code stellt echte
Gesprächsrollen bereit. Dass diese Änderung allein die Modellqualität verbessert,
ist eine Hypothese und muss am echten Modell geprüft werden.

## Umsetzung: `dialogue-v3-conversation`

- **Echte Unterhaltung:** Der GPU-Interpreter erhält Systemregeln, ursprünglichen
  Nutzerwunsch, tatsächlich gestellte Assistentenfrage und die neue Antwort als
  getrennte Nachrichten. Das interne JSON bleibt für Transport/Diagnose erhalten.
- **Geklärte Dimensionen:** Explizites „vertikal/horizontal“ sowie benannte
  Dicke/Breite schließen eine erneute Achsenfrage im Schema aus. Das setzt keine
  Bearbeitung und wählt keinen Warping-Regler; Operation und Richtung bleiben
  Modellaufgabe. Eine weitere unbegründete Rückfrage ist dadurch nicht automatisch
  semantisch richtig und zählt im Modelltest weiterhin als Fehler.
- **Konkrete Modellfragen:** Das fünfte Feld `clarification` enthält bei einer
  Rückfrage einen deutschen Text mit höchstens 240 Zeichen; bei Bearbeitung und
  No-op ist es `null`. Die Oberfläche zeigt diesen Text unverändert als Text an.
  `question` bleibt für Frageart und passende Antwortbuttons zuständig.
- **Übersetzungsregeln:** Der deutsche Prompt erklärt beschreibende Zielwünsche
  mit „war/ist/waren“, Position gegenüber Augenöffnung sowie Ober-/Unterlippendicke.
  Beispiele verbinden natürliche Sprache mit vorhandenen Katalogoperationen.
  Es gibt keine neue Regex-Tabelle, die aus diesen Beispielsätzen Edits erzeugt.
- **Erhaltener Bezug:** Ein Fragment wie „Die Höhe des rechten Auges“ behält den
  offenen Wunsch. Beim Wechsel zu einem anderen Merkmal wird dieser verworfen.
  Bei der Begrenzung auf vier offene Beiträge bleibt der ursprüngliche Wunsch
  erhalten, statt durch wiederholte Rückfragen aus dem Kontext zu fallen.
- **Kompatibilität:** Alte vierfeldrige Exportdateien bleiben lesbar. Produktive
  Modellantworten müssen das neue Fünffeldformat erfüllen. Browser/Dienst
  verlangen `face-dialogue-v3`; ein alter laufender Dienst reicht nicht aus.

Beispiel einer eindeutigen Bearbeitung:

```json
{
  "action": "lower_lip.lower_thickness.increase",
  "intensity": "strong",
  "selection": "all",
  "question": "none",
  "clarification": null
}
```

## Welche Rückfragen fachlich sinnvoll bleiben

„Die Augenbrauen waren angewinkelter“ kann einen stärkeren Bogen/Knick oder
eine Drehung meinen. Eine konkrete Frage nach diesen Alternativen ist sinnvoll;
eine pauschale Frage nach dem bereits genannten Merkmal hilft nicht.

Für die Nasenflügel gibt es Breiten- und Anhebungsregler, aber keinen allgemeinen
Volumen-/Gesamtgrößenregler. „Deutlich breiter“ kann direkt `alar_width.increase`
mit Intensität `strong` auslösen. „Deutlich größer“ soll konkret nach Breite
oder Lage fragen. Stillschweigend nur die Breite zu verändern wäre dieselbe Art
falscher Ersetzung, die beim Verkleinern der ganzen Nase vermieden werden soll.

„Die Höhe des rechten Auges“ nennt allein keine Richtung; mit dem vorherigen
„war höher“ ist der Bezug aber vorhanden. Vertikal bedeutet im Bild nach oben
`shift_y.decrease`, weil positive Bild-Y-Werte nach unten verlaufen.

## Prüfung und Iteration

73 technische Tests bestehen. Sie prüfen Nachrichtenrollen, Achsensperre, konkrete
Fragenanzeige, erhaltenen Kontext, Exporte, Modellwiederverwendung und echtes
iteratives Warping. Der tatsächliche `lm-format-enforcer`-Parser wurde mit dem
neuen Schema ausgeführt: Unterlippendicke und eine vertikale Antwort erlauben
eine Bearbeitung, aber keine erneute Achsenfrage. Der eingefrorene Vertrag
funktioniert mit den gleichen Helfern. Eine kurze Achsenunterhaltung benötigt
mit dem vorhandenen Qwen3-14B-Tokenizer rund 1.534 Eingabetokens und passt in
den unveränderten 4.096-Token-Kontext. Rückfragen dürfen bis zu 256 Ausgabetokens
nutzen; der eingefrorene `semantic-v1`-Vergleich bleibt unverändert.

Ein Headless-Edge-Lauf mit echtem MediaPipe und echtem Warping prüft außerdem
Themenwechsel, Lippenwünsche, Fehleranzeige ohne veraltete Antwortbuttons,
Seiten-/Achsenantwort, weitere Änderung am aktuellen Bild, Undo/Reset und
pixelgleiche manuelle Wiederholung am richtigen Schrittbild. Er hatte keine
JavaScript-Fehler. Die LLM-Antworten dieses Browserlaufs waren kontrolliert
ersetzt; daraus folgt ausdrücklich keine Aussage zum neuen Sprachverständnis.

Das neue Dienst-Notebook prüft **13 echte Modellantworten**, einschließlich der
gemeldeten Formulierungen und der Antworten „Vertikal“ und „Bildrechts“ mit dem
tatsächlich vorher erzeugten Kontext. Es vergleicht semantische Sollwerte,
verlangt bei Mehrdeutigkeit einen konkreten Formaspekt in der Frage und protokolliert
Rohantworten/Fehler unter `dialogue_check`. Ungültige Antworten, fehlende
Folgekontexte und Laufzeitfehler zählen nicht als Erfolg. Die Fälle sind
Regressionen, zum Teil auch Promptbeispiele, kein unabhängiger allgemeiner
Sprachbenchmark. Weitere freie manuelle Formulierungen bleiben erforderlich.

**Noch kein neuer Live-Erfolgsnachweis:** Aus dieser lokalen Umgebung lässt
sich der neue Interpreter nicht in den bereits laufenden Colab-Prozess
einspielen. Die Auswertung des 13-Fälle-Laufs muss in Colab erfolgen. Bis deren
Ausgabe vorliegt, ist die Qualität des überarbeiteten Prompts nicht bestätigt.

Damit die Iteration nicht jedes Mal die Gewichte neu laden muss, kann das
aktualisierte Notebook veraltete Module aus einem bekannten früheren
`composite_edit_demo`-Bundle ablösen. Es beendet vorher den bisherigen Textdienst,
prüft auf eine laufende Widget-Bearbeitung und bindet danach dieselben
Modell-/Tokenizerobjekte an die neue Interpreterklasse. Fremde Projektpfade
werden nicht entfernt; dafür bleibt eine frische Laufzeit erforderlich.

Zum Anwenden lokalen Browser-Server neu starten, das aktualisierte
`notebooks/browser_app/browser_llm_service.ipynb` ausführen und die neue Verbindung
eintragen. Die Modellprüfung kann auf einer T4 etwa ein bis zwei Minuten
benötigen. **Eine bestandene technische Simulation ist keine bestandene
Modellprüfung.**
