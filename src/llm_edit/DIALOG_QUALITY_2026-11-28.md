# Sprachverständnis und beantwortete Rückfragen

Aktuell: `dialogue-v3.1-explicit-selection`, Laufzeitprotokoll `face-dialogue-v3.1`.

## Echter GPU-Lauf von v3 und nachfolgender Fix

Der Nutzer hat einen echten Qwen3-14B-Lauf mit **9/13 bestandenen Fällen**
bereitgestellt. Unterlippendicke, höhere Position des rechten Auges,
Nasenrücken-/Nasenflügelbreite sowie die Antwort „Vertikal“ wurden richtig
übersetzt. Es gab zwei direkte Fehler:

- „Das Auge deutlich größer“ wurde als `eyes.size.increase / all` interpretiert.
  Ein einzelnes Auge ohne Seite darf nicht beide Augen bearbeiten.
- Die separat offenere rechte Unterlippenhälfte führte erneut zu `question=axis`
  statt einer Nichtunterstützt-Meldung.

„Bildrechts“ und der folgende Themenwechsel zur Oberlippe konnten mangels
vorheriger tatsächlicher Seitenrückfrage nicht getestet werden. Das sind zwei
blockierte Folgetests, keine zwei zusätzlichen direkten Modellfehler. Tatsächlich
wurden elf Inferenzaufrufe ausgeführt: neun bestanden, zwei falsch.
Die Zusammenfassung weist diese Kategorien jetzt getrennt aus, ohne blockierte
Fälle als bestanden zu zählen oder künstlichen Modellkontext einzusetzen.

Der Lauf enthielt außerdem eine wichtige Warnung: Transformers übernahm die
Modellvorgabe `do_sample=True` trotz des von uns erstellten
`GenerationConfig(do_sample=False)`. Das ist in der verwendeten Version möglich,
weil Werte, die dem allgemeinen Bibliotheksstandard entsprechen, mit
modellspezifischen Vorgaben aufgefüllt werden. Danach angewandte direkte
Generierungsargumente haben Vorrang. Der
[offizielle Quellcode von Transformers 4.57.1](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/generation/utils.py#L1629-L1674)
zeigt diese Reihenfolge. Unser bisheriger Aufruf übergab kein direktes
`do_sample`-Argument und konnte so ungewollt Sampling aktivieren.

**v3.1 behebt diese Konfigurationslücke:** Direkte Generierungsargumente legen
`do_sample=False`, `num_beams=1` und neutrale Samplingparameter fest;
`use_model_defaults=False` unterbindet zusätzlich das Auffüllen einer eigenen
Konfiguration. Vor jeder Inferenz löst die installierte Transformers-Laufzeit
die effektive Konfiguration auf. Abweichendes Sampling wird abgewiesen. Die
tatsächlichen Einstellungen stehen pro Antwort unter `generation_settings`
und werden im Modelltest ausgegeben. Greedy bedeutet keine Zufallsauswahl der
Ausgabetokens; es ist keine Zusicherung identischer Ergebnisse über verschiedene
GPU-/Bibliotheksversionen hinweg.

Die Konfigurationsauflösung wurde lokal mit dem tatsächlichen Resolver der
installierten Version 4.57.6 ohne Modellgewichte ausgeführt: Alter Aufruf wird zu
Sampling mit Temperatur 0,6, neuer Aufruf zu `greedy_search`. Die betreffende
Merge-Logik wurde zusätzlich im offiziellen 4.57.1-Quellcode geprüft. Die
historischen GPU-Berichte bleiben unverändert; ihre beschreibenden
`do_sample=False`-Metadaten reichen rückblickend nicht als Nachweis wirksamen
Greedy-Decodings.

Weitere gezielte Absicherungen in v3.1:

- Ein explizit einzelnes Auge/Ohr/eine Braue ohne Seite hat keine zulässige
  Bearbeitungsvariante. Ein Plural erlaubt dagegen nur `all`; ausdrücklich
  genannte Seiten bleiben auswählbar. Die Grammatik entscheidet damit nicht,
  welcher Regler oder welche Intensität zum Wunsch passt.
- Eine bereits benannte Öffnung ist keine ungeklärte Breite-/Dicke-Achse. Die
  beobachtete falsche Achsenfrage ist dafür ausgeschlossen. Der Prompt erklärt
  ausdrücklich die fehlende Öffnungsoperation der isolierten Unterlippe und
  enthält den gemeldeten Fall als Nichtunterstützt-Beispiel. Eine andere falsche
  semantische Zuordnung kann erst der nächste echte Modelllauf ausschließen.

Der 9/13-Lauf belegt den Stand vor diesen Änderungen. **Für v3.1 liegt noch kein
neuer GPU-Lauf vor.** Ein höheres Ergebnis wird nicht aus lokalen Tests abgeleitet.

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

## Gemeinsame Grundlage: Dialog v3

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

76 technische Tests bestehen. Sie prüfen Nachrichtenrollen, Achsensperre, konkrete
Fragenanzeige, erhaltenen Kontext, Exporte, Modellwiederverwendung und echtes
iteratives Warping. Der tatsächliche `lm-format-enforcer`-Parser wurde mit dem
neuen Schema ausgeführt: Unterlippendicke und eine vertikale Antwort erlauben
eine Bearbeitung, aber keine erneute Achsenfrage. Der eingefrorene Vertrag
funktioniert mit den gleichen Helfern. Eine kurze Achsenunterhaltung benötigt
mit dem vorhandenen Qwen3-14B-Tokenizer in v3 rund 1.534 Eingabetokens und passt in
den unveränderten 4.096-Token-Kontext. Rückfragen dürfen bis zu 256 Ausgabetokens
nutzen; der eingefrorene `semantic-v1`-Vergleich bleibt unverändert.

Ein Headless-Edge-Lauf mit echtem MediaPipe und echtem Warping prüft außerdem
Themenwechsel, Lippenwünsche, Fehleranzeige ohne veraltete Antwortbuttons,
Seiten-/Achsenantwort, weitere Änderung am aktuellen Bild, Undo/Reset und
pixelgleiche manuelle Wiederholung am richtigen Schrittbild. Er hatte keine
JavaScript-Fehler. Die LLM-Antworten dieses Browserlaufs waren kontrolliert
ersetzt; daraus folgt ausdrücklich keine Aussage zum neuen Sprachverständnis.

Das neue Dienst-Notebook prüft **13 Fälle mit echten Modellantworten**, einschließlich der
gemeldeten Formulierungen und der Antworten „Vertikal“ und „Bildrechts“ mit dem
tatsächlich vorher erzeugten Kontext. Es vergleicht semantische Sollwerte,
verlangt bei Mehrdeutigkeit einen konkreten Formaspekt in der Frage und protokolliert
Rohantworten/Fehler unter `dialogue_check`. Ungültige Antworten, fehlende
Folgekontexte und Laufzeitfehler zählen nicht als Erfolg. Die Fälle sind
Regressionen, zum Teil auch Promptbeispiele, kein unabhängiger allgemeiner
Sprachbenchmark. Weitere freie manuelle Formulierungen bleiben erforderlich.

**Prüfgrenze:** Der bereitgestellte echte Lauf bestätigt 9/13 für v3. Die
Auswertung nach dem v3.1-Fix muss erneut in Colab erfolgen. Die lokalen
Grammatik-/Konfigurationstests ersetzen diese Prüfung nicht.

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
