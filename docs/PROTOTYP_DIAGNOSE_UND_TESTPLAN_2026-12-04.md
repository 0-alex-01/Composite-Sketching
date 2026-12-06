# Vom Sprachtest zur gemeinsamen Testoberfläche

Stand: 4. Dezember 2026. Branch `feature/appearance-validation-actions`.
Der Main-Branch bleibt unverändert. Zieltermin: Sonntag, 6. Dezember.

## Was der eingereichte Qwen-Lauf tatsächlich zeigt

Der Nutzer hat die Konsolenausgabe des 20-Fälle-Notebooks geliefert:
**13/20 exakt korrekt, ein ungültiger Auftrag, keine Bearbeitung statt einer
erwarteten Rückfrage/Nichtänderung/Hilfe.** Die vollständigen Rohantworten,
Rückfragetexte und Speichermessungen liegen mit diesem Ausschnitt nicht vor.
Er ist eine echte gemeldete Ausgangsmessung, kein lokal nachgestellter Modelllauf.

| Fall | Beobachtet | Erwartet und Einordnung |
|---|---|---|
| `warp_nose` | `nose.bridge_width` | `nose.width`: Gesamtmerkmal wurde mit Teilmerkmal verwechselt. Das erklärt einen falschen Regler, beweist aber keinen Fehler im Warping selbst. |
| `hair_gray` | `brightness.decrease` | `recolor.gray`: Zielfarbe wurde als Helligkeitsänderung verstanden. |
| `beard_color` | `brightness.decrease` | `recolor.dark_brown`: benannte dunkle Farbe wurde auf „dunkler“ reduziert. |
| `moustache` | `clarify.ambiguous_side` | `add.moustache`, mittel, ganzer Schnurrbart. Für einen gewöhnlichen Schnurrbart fehlt keine Bildseite. |
| `remove_beard` | richtiger Entfernungsauftrag, `strong` | Der feste Fall erwartet `small`. Der Adapter erzeugt bei allen drei Intensitäten denselben Entfernungsauftrag. Strenger JSON-Fehler, derzeit gleiche Werkzeugwirkung. |
| `remove_moustache` | Validator lehnt Seitenauswahl ab | Entfernung des ganzen Schnurrbarts, `selection=all`. Die konkrete Rohantwort fehlt; aus der Fehlermeldung lässt sich die gewählte Seite nicht rekonstruieren. |
| `unclear_beard` | `clarify.ambiguous_side` | `clarify.ambiguous`: Nach Stil bzw. gewünschter Änderung fragen. Es wurde richtigerweise kein Bildauftrag erzeugt, aber die Frage zielt auf die falsche Information. |

Die sieben Fehler haben unterschiedliche Bedeutung. **„Unerlaubte
Bearbeitungen=0“ heißt nur, dass in den sechs Kontrollfällen kein Edit statt
Hilfe/Rückfrage/Nichtänderung ausgegeben wurde.** Ein formal gültiger, inhaltlich
falscher Regler oder Farbauftrag kann trotzdem entstehen.

Die genaue interne Ursache lässt sich aus einem Lauf nicht beweisen. Im Code
sind jedoch zwei konkrete Schwächen unserer Anbindung sichtbar:

1. Das bisherige Schema erlaubte Kombinationen, die der Validator anschließend
   ablehnt: Bart mit Bildseite, falsche regionale Farbpalette und frei kombinierte
   Warping-Regionen/Operationen. Das ist eine Lücke zwischen Generierung und
   Ausführungsvertrag, keine fehlende GPU-Leistung.
2. Der Prompt enthielt Regeln und den kompletten Katalog, aber kaum Beispiele,
   welche benachbarten Bedeutungen auseinanderzuhalten sind. Die beobachteten
   Farb-, Nasen- und Seitenfehler passen zu dieser Schwäche. Das ist eine
   begründete Hypothese, kein Nachweis einer bestimmten internen Modellursache.

Das Modell bleibt vorerst Qwen3-14B. Vor einem Modellwechsel oder Training
testen wir die präzisere Aufgabenbeschreibung bei denselben Gewichten.
Mehr GPU-Speicher macht einen falsch verstandenen Farbauftrag nicht korrekt.

## Heute umgesetzt, ohne neuronale GPU-Tests

### Vertrag und Prompt `face-actions-v1.1`

- Das für **jede** Eingabe identische Schema enthält jetzt je Region gültige
  Warping-Operationen, je Farbregion gültige Paletten und Seiten sowie getrennte
  Bartzweige für Hinzufügen und Entfernen. Bartaufträge erlauben nur `all`;
  Entfernen erlaubt nur die drei unterstützten Bereiche und `color=current`.
- Der unabhängige Validator bleibt vor jeder Ausführung erhalten. Grammatik
  ersetzt keine Prüfung von Status, Rückfrage und Ausführbarkeit.
- Der Prompt grenzt ganze Nase/Nasenrücken, benannte Farbe/relative Helligkeit
  und Schnurrbart/einzelnes Auge ausdrücklich gegeneinander ab. Allgemeine
  deutsche Gegenbeispiele illustrieren diese Unterschiede. Die 20 Testtexte
  und Sollwerte bleiben unverändert.
- Bei Entfernung ist `small` die kanonische Ausgabe, da Intensität dort keine
  partielle Rasur steuert. Auch weiterhin gültige alte Entfernungsaufträge mit
  `medium` oder `strong` bleiben im Validator erlaubt.

Das ist **kein nachgeschalteter deutscher Keyword-Router**: Qwen muss die
Bedeutung weiterhin selbst auswählen. Es gibt keine Textsuche, die seine
Farb-, Regler- oder Stilentscheidung ersetzt. Regeln, Beispiele und Schema
beschreiben die Werkzeuge, ohne Modellgewichte zu trainieren.

### Ehrlichere Diagnose bei unverändertem Bestehenskriterium

Der Bericht zeigt pro Abweichung die Felder mit Soll- und Istwert. Eine
zusätzliche Kennzahl kennzeichnet gleiche Werkzeugaufträge trotz unterschiedlicher
JSON-Ausgabe. Dafür werden bei Entfernungen die tatsächlichen Adapterpläne
verglichen. Die strenge Quote und das Ziel **mindestens 18/20** bleiben bestehen.
Die gemeldeten 13/20 werden nicht nachträglich als verbesserter Modelllauf ausgegeben.

Prompt, Schema und Validator erhalten getrennte Hashes im Bericht. Frühere
Berichte bleiben als Ausgangsmessungen erhalten; die Prüfung der aktuellen
Fassung akzeptiert keine veralteten Prompt-/Schema-Snapshots als aktuellen Erfolg.

### Testfälle direkt in der bestehenden Browserseite

Start:

```powershell
.venv/Scripts/python.exe -m src.appearance
```

Unter **4 / Textauftrag oder JSON getrennt prüfen → Testfälle vorbereiten**:

1. Einen der 20 festen Fälle wählen.
2. **Referenz-JSON ohne LLM laden** validiert den Sollauftrag und zeigt dessen
   Werkzeugplan. Ein Bild und eine GPU sind dafür nicht erforderlich. Ein
   Rückfragetext in einer Referenz ist ausdrücklich nur ein Platzhalter.
3. Für Farben und Bart Bild laden, Maske vorbereiten, korrigieren und bestätigen.
   Farben laufen lokal. Inpainting braucht erst bei der Ausführung SDXL.
   Warping-JSON bleibt bis zur Zusammenführung über den bestehenden Weg ausführbar.
4. Später Qwen verbinden, **Testtext übernehmen → Nur Text interpretieren**.
   Die Anzeige vergleicht die Modellentscheidung mit dem gewählten Sollauftrag.
   Dabei wird noch kein Bild verändert.

Die Referenz ist kein Modellresultat. Die neue Auswahl bildet noch keine
gemeinsame Bildhistorie zwischen Warping und Appearance ab.

## Konzept der gemeinsamen Oberfläche

Die gemeinsame Oberfläche ist der nächste größere Umsetzungsschritt. Heute
wurde die Testvorbereitung ergänzt; die beiden Bildzustände sind noch nicht
zu einer Anwendung migriert. Eine bloße Einbettung beider Seiten würde die
bisherigen voneinander abweichenden Bild- und Dialogzustände weiterführen.

Vorgesehenes Layout:

```text
[ Bild laden ]  [ Rückgängig ] [ Original wiederherstellen ] [ Ergebnis laden ]
Modellstatus: Qwen … | SDXL … | aktuelles Arbeitsbild: Schritt …

┌────────────────┬──────────────────┬─────────────────────┐
│ Uploadoriginal │ Ergebnisvorschau │ Differenz           │
│                │                  │ Original / letzter  │
│                │                  │ übernommener Stand  │
└────────────────┴──────────────────┴─────────────────────┘

[ Textbearbeitung ] [ Manuelle Werkzeuge ] [ Testfälle ]

Text: Verlauf + Eingabefeld + konkrete Rückfragen
Manuell: Warping | Farbe | Bart/Frisur, jeweils passende Regler
Testfälle: Referenzauftrag | Qwen-Interpretation | Bildmodell getrennt testen

[ Verstanden: … ]  [ Maske ansehen/korrigieren ] [ Anwenden ] [ Übernehmen ]
Aufklappbar: Rohantwort | validiertes JSON | Werkzeugparameter | Laufzeiten
```

Der Bildvergleich bleibt beim Werkzeugwechsel erhalten. Original bleibt der
Upload; das Arbeitsbild ist der zuletzt ausdrücklich übernommene Stand. Eine
Vorschau verändert diesen Stand nicht. Unterschiede zum Original und zum letzten
Stand werden getrennt bezeichnet. Bild, Masken, JSON, Parameter, Messwerte und
Fehler lassen sich gemeinsam als Testpaket herunterladen.

### Backend: ein Bildzustand, bestehende Werkzeuge

```mermaid
flowchart LR
  UI[Gemeinsame Oberfläche] --> API[Lokale Auftragsverwaltung]
  API --> State[Eine Bildrevision und Historie]
  API --> Intent[Validierter gemeinsamer Auftrag]
  Qwen[Qwen Textdienst] --> Intent
  Intent --> Warp[Bestehendes Warping]
  Intent --> Color[Lokale Farbkorrektur]
  Intent --> Mask[Maskenvorschlag und Freigabe]
  Mask --> SDXL[SDXL Bilddienst]
  Warp --> Result[Einheitliche Ergebnisartefakte]
  Color --> Result
  SDXL --> Result
  Result --> State
```

1. Die lokale Auftragsverwaltung besitzt Bildrevision und Historie; Qwen und
   SDXL erhalten keine eigene, konkurrierende „aktuelle“ Bildversion.
2. Der bestehende Warping-Code wird über einen Adapter an denselben aktuellen
   Bildstand angeschlossen. Reglerwerte und Geometrie werden dabei nicht neu
   implementiert. Die 136 katalogisierten Regler bedeuten weiterhin nicht,
   dass für jeden bereits automatische Landmarken verfügbar sind.
3. Alle Werkzeuge schreiben einheitliche Ergebnisartefakte. Die bestehende
   exakte Schutzprüfung außerhalb einer Inpainting-/Farbmaske bleibt erhalten.
   Eine Warping-Differenz ist eine Diagnose, keine automatisch genehmigte
   Inpainting-Maske; diese Bedeutungen werden nicht vermischt.
4. Nach Übernahme entsteht eine neue Revision. Alte Maskenfreigaben,
   vorbereitete Aufträge und Ergebnisse dürfen nicht auf diese Revision
   angewendet werden. Undo stellt einen konkreten früheren Bildstand wieder her.
5. Textinterpretation, Maskenerkennung und Bildgenerierung bleiben getrennte
   Auftragsphasen mit Fortschritt und Fehlerstatus. Verbindungsfehler wiederholen
   keinen Bildauftrag automatisch. Referenz-JSON und gespeicherte echte
   Modellantworten können die Sprachstufe für Diagnosen ausdrücklich ersetzen.

Die Umstellung erfolgt zuerst mit lokalen Referenzaufträgen: Upload → Farbe →
Übernahme → Warping → Übernahme → Undo. Erst wenn dabei Bildrevision und Historie
stimmen, wird der gemeinsame Textdialog angeschlossen. Der alte Warping-Dialog
verwendet ein anderes Schema und eigene Kontextregeln; ihn unverändert über den
neuen Farb-/Bartvertrag zu legen, wäre keine zuverlässige Integration.

## Testreihenfolge ohne verlorene GPU-Zeit

| Zeitpunkt | Test | Fertig, wenn |
|---|---|---|
| Vor GPU | Referenz-JSON, Werkzeugzuordnung, lokale Farben, Bildrevisionen und Masken | Fehler lassen sich ohne Sprachmodell reproduzieren; keine Bildänderung bei Rückfrage/ungültigem Auftrag. |
| Qwen einmal geladen | Die unveränderten 20 Textfälle im Notebook, **ohne Tunnel** | Bericht mit echten Rohantworten liegt vor; strenge Quote mindestens 18/20 und keine Kontrollfall-Bearbeitung. Sonst gezielt die Abweichungen prüfen. |
| Noch in derselben Qwen-Sitzung | Einige neue eigene Formulierungen sowie Gegenbeispiele | Ergebnis funktioniert über die festen Testtexte hinaus; falsche klare Aufträge werden nicht als erfolgreiche Bildtests behandelt. |
| Separate SDXL-Sitzung | Zuvor kontrollierte Aufträge und Masken, feste Seeds | Bildqualität und Maskengrenzen bewertet; JSON-/Maskenfehler sind vorher ausgeschlossen. |
| Danach | Kleine gemeinsame Sequenz mit Undo, Übernahme und absichtlichem Verbindungsabbruch | Ein Bildstand bleibt nachvollziehbar; kein doppelter oder veralteter Auftrag wird angewendet. |

Für die Maskenreihe zunächst `05555` als negativen Bartfall und mindestens
`05333`, `05992` als echte Bartfälle verwenden. Dazu ein bartloses Gesicht mit
Erstellungsmaske, ein Haarbild und ein Irisbild. Pro Inpainting-Fall anfangs
denselben Seed und dieselben Parameter benutzen; erst nach einer brauchbaren
Referenz gezielt eine Variable ändern. Größere Masken sind eine testbare
Werkzeugoption, kein Ersatz für die Kontrolle, welche Fläche verändert werden darf.

Die überarbeitete Datei ist
[`face_actions_qwen.ipynb`](../notebooks/appearance/face_actions_qwen.ipynb).
Passende bereits geladene Qwen-Gewichte werden wiederverwendet; ein neuer Prompt
erzwingt keinen erneuten Gewichtedownload. Das Notebook benötigt für die 20
Sprachfälle weder Browserverbindung noch Cloudflare/ngrok. Der bestehende
[GPU-Betriebsplan](../src/face_actions/GPU_BETRIEB.md) mit getrennten Qwen-/SDXL-
Arbeitsschritten bleibt bestehen. Neue Speicher- oder Qualitätswerte werden
erst aus tatsächlichen GPU-Berichten abgeleitet.

## Ausgeführte lokale Prüfungen

- Die reale `lm-format-enforcer`-Grammatik wurde mit allen 136 Warping-Paaren
  und 20 Referenzentscheidungen geprüft, jeweils auch mit umgekehrter Reihenfolge
  der Aktionsfelder. Sieben ungültige Kombinationen wurden in beiden
  Feldreihenfolgen abgewiesen. Das ist ein Format-/Fähigkeitstest, kein Sprachtest.
- Der lokale Qwen-Tokenizer zählt 2.667 Prompt-Tokens für die Beispielanfrage;
  mit 384 Ausgabetokens liegt das unter dem Kontextlimit von 8.192. Es wurden
  dafür keine Modellgewichte geladen.
- Ein echter Headless-Edge-Lauf prüfte alle 20 Referenzen ohne Bild/GPU,
  eine passende und eine absichtlich falsche ersetzte Textantwort, genaue
  Feldabweichungen, gesperrte Bildaktionen ohne Upload und mobile Darstellung.
  Keine JavaScript-Fehler. Temporäre Hilfsskripte/Screenshots liegen in `.cache`.
- Neue Tests sichern die getrennten strengen/ausführungsbezogenen Kennzahlen
  und die eigenständige Colab-Auswertung ohne lokale Bildmodule ab.
- **158 automatisierte Tests bestanden**, einschließlich bestehender Warping-,
  Dialog-, Browser-, Notebook-, Appearance- und Transportprüfungen. Auch die
  Notebookzellen kompilieren, und das eingebettete Quellpaket wird geprüft.
  Dies ist keine neuronale Modellquote.

Die neue Qwen-Quote ist ausdrücklich **noch nicht gemessen**. Der gemeldete
Ausgangspunkt bleibt 13/20. Die bestehende Sonntags-Funktionsliste bleibt
[hier verbindlich festgehalten](PROTOTYPE_BIS_SONNTAG.md).
