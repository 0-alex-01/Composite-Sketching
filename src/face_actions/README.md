# Qwen: gemeinsamer Auftrag für Warping, Farbe und Bart

Stand: 4. Dezember 2026, Branch `feature/appearance-validation-actions`.
Der eingereichte Qwen-Lauf der vorherigen Fassung erreichte **13/20**, ein
ungültiger Auftrag, keine Bearbeitung in den Kontrollfällen. Prompt und Schema
sind jetzt als `face-actions-v1.1` überarbeitet; die neue Sprachquote ist noch
nicht gemessen. Lokale Vertrags-, Adapter- und Transporttests sind keine echten
Qwen-Sprachtests. [Diagnose und Plan der gemeinsamen Oberfläche](../../docs/PROTOTYP_DIAGNOSE_UND_TESTPLAN_2026-12-04.md).

## Was Qwen entscheidet und was festgelegt bleibt

Qwen interpretiert den vollständigen Text: Werkzeug, Merkmal, Operation,
Richtung, Intensität, Bildseite, Farbe, Bartstil, Nichtänderung oder Rückfrage.
Im neuen Weg gibt es keine deutsche Regex-/Wortlistenfunktion, die die
Modellentscheidung nachträglich auswählt oder korrigiert. Alle Eingaben erhalten
denselben Werkzeugvertrag. Das vorhandene vortrainierte Qwen3-14B bleibt das
Modell; es findet kein Training statt.

Festgelegt sind die **Fähigkeiten und Grenzen**: gültige Reglerkombinationen,
Farbpalette, fünf Bartstile und begrenzte numerische Werkzeugparameter. Eine
validierte semantische Farbe `brown` wird beispielsweise deterministisch auf
einen Farbwert abgebildet. Der Bartstil wird in eine definierte Bearbeitungsfläche
und eine englische Bildbeschreibung übersetzt. Das ist die überprüfbare
Werkzeugschnittstelle, nicht die Sprachinterpretation.

Eine neue Fähigkeit lässt sich später im Katalog, Validator, Adapter und in
Testfällen ergänzen. Unbekannte Eigenschaften führen jetzt zur Rückfrage;
es gibt keinen beliebigen Stable-Diffusion-Fallback.

## Gemeinsames JSON

Die maschinenlesbare Definition ist [action.schema.json](action.schema.json),
die maßgebliche zusätzliche Kombinationsprüfung [contract.py](contract.py).
Die JSON-Grammatik beschränkt bereits Region-/Reglerpaare, Farbpaletten und
erlaubte Seiten. Vor jeder Vorbereitung und Ausführung prüft der Validator
zusätzlich den vollständigen Auftrag und seine Zustandskombinationen. Keine
dieser Strukturprüfungen beweist, dass der Benutzerwunsch richtig verstanden wurde.

```json
{
  "schema_version": 1,
  "status": "edit",
  "action": {
    "tool": "inpaint",
    "region": "beard",
    "operation": "add",
    "style": "moustache",
    "color": "blond",
    "intensity": "medium",
    "selection": "all",
    "reference": "current"
  },
  "reason": null,
  "question": null
}
```

Das beschreibt **eine** Änderung: einen blonden Schnurrbart hinzufügen.
Stil und Farbe eines neuen Bartes dürfen gemeinsam in diesem einen Auftrag
stehen. Zwei unabhängige Änderungen, etwa Augenfarbe und Nasenbreite, führen
weiterhin zu einer Rückfrage. Nicht angegebene neue Bartfarbe heißt `current`.

| Werkzeug | Unterstützte Bedeutung | Ausführung |
|---|---|---|
| `warp` | bestehende 136 Regler, Richtung, drei Intensitäten, erlaubte Seiten | Adapter liefert bisherigen validierten Warping-Auftrag; bestehende Anwendung/CLI |
| `color/recolor` | Haar-, Bart- oder Irisfarbe aus passender Palette | lokale CIELAB-Farbkorrektur |
| `color/brightness` | Haare, Bart, Iris oder Haut heller/dunkler | lokale, begrenzte Helligkeitsänderung |
| `inpaint/add` | `full_beard`, `moustache`, `goatee`, `stubble`, `beard_only` | passende Maske und SDXL-Auftrag |
| `inpaint/remove` | ganzer Bart, nur Schnurrbart, Bart ohne Schnurrbart | Erkennungsmaske, zwingende Prüfung, SDXL |

`goatee` bedeutet hier Kinnbart ohne Schnurrbart und Wangenbart. Seine Fläche
wird entsprechend eingeschränkt. `stubble` umfasst Wangen, Kinn und Oberlippe.
Bei Entfernung ist die Farbe zwingend `current`: Eine zusätzliche Farbänderung
wird nicht untergeschoben. Neue Frisuren bleiben im manuellen Inpainting-Panel;
Textaufträge dafür werden vorerst als nicht unterstützt behandelt.

Bei `clarify` ist `action: null`; Qwen muss eine konkrete deutsche Rückfrage
liefern. `noop` und `help` enthalten ebenfalls keinen ausführbaren Auftrag.
Links/rechts beziehen sich standardmäßig auf die Bildansicht. Ein einzelnes
Auge ohne Seite braucht eine Rückfrage. Der neue Testbereich ersetzt noch
nicht das Dialoggedächtnis der bestehenden Warping-Anwendung.

## Begrenzte Zahlen und Bildprüfung

Warping verwendet weiterhin die bestehenden drei Reglerstufen. Farbe verwendet
Farbanteile 0,35 / 0,60 / 0,85; relative Helligkeit ±4 / ±8 / ±12 CIELAB-L*-Punkte.
Die Iris erhält ihre ursprüngliche Helligkeit. Haar-/Bartfärbung darf diese zur
Zielfarbe verschieben, damit Blond und Schwarz überhaupt unterscheidbar werden.

Bei neuen Bärten beeinflusst Intensität die Beschreibung der Haardichte. Sie
ist kein Versprechen einer messbar linearen Pixeldichte. Entfernung betrifft
die gesamte freigegebene Haarfläche; „leicht entfernen“ erzeugt keinen
willkürlichen halben Restbart. SDXL-Parameter bleiben 25 Schritte, 1024 Pixel,
Seed 42, Textbindung 7,5 und Stärke 0,99. Änderungen daran sind im getrennten
manuellen Testweg möglich. Größere Masken sind nicht pauschal besser; siehe
[Erkennung und Maskenprüfung](../appearance/DETECTION_REVIEW_2026-12-01.md).

Die Ausführung übersetzt den validierten Auftrag **auf dem Server**. Ein Client
kann diesem Weg keine zusätzlichen SDXL-Prompts, Zahlenwerte oder Dateipfade
unterschieben. Eine passende Maskenvorbereitung für genau diesen Auftrag und
dieselbe Bildrevision ist erforderlich. Vor der Anwendung muss die konkrete
Maske bestätigt sein. Ungültiges JSON, doppelte Felder, falsche Paletten,
unbekannte Werkzeuge und widersprüchliche Zustände erzeugen kein Ergebnis.

Ein semantisch falscher, aber formal gültiger Modellwunsch lässt sich durch
Schemas allein nicht zuverlässig erkennen. Deshalb bleiben JSON, Parameter,
Maskenvorschau, Rückfragen und der echte Sprachvergleich sichtbar.

## Drei getrennte Testwege

### A: Erkennung und Bildmodell ohne Qwen

Wie bisher `python -m src.appearance` starten und die Abschnitte 1–3 verwenden.
Bereich, Maske, Farbe oder englische SDXL-Beschreibung manuell wählen. Dafür ist
kein Qwen-Dienst nötig. Die automatische Haar-/Bartmaske muss bestätigt werden.
CPU-Vergleich und Anleitung: [Detection Review](../appearance/DETECTION_REVIEW_2026-12-01.md).

### B: Gemeinsames JSON ohne Qwen

Auf derselben Seite unter **4 / Textauftrag oder JSON getrennt prüfen**:

Unter **Testfälle vorbereiten – ohne GPU** lassen sich die festen 20 Fälle
auswählen. **Referenz-JSON ohne LLM laden** validiert den erwarteten Auftrag;
**Testtext übernehmen** bereitet die spätere Qwen-Abfrage vor. Das Laden einer
Referenz verändert kein Bild und ist ausdrücklich kein bestandener Sprachtest.
Eine echte Qwen-Antwort zum ausgewählten Testtext wird feldweise mit dem
Sollauftrag verglichen.

1. JSON einfügen, **JSON und Zuordnung prüfen** drücken. Das funktioniert ohne Bild.
2. Angezeigte Werkzeugparameter mit dem beabsichtigten Auftrag vergleichen.
3. Bild laden, **Maske für diesen Auftrag vorbereiten**.
4. Maske kontrollieren, bei Bedarf zeichnen/radieren, **Maske geprüft** bestätigen.
5. **JSON-Auftrag anwenden**. Farbe läuft lokal; Bartgenerierung braucht den
   getrennten SDXL-Dienst. Ergebnis und Differenz erscheinen wie bisher.

Dies verwendet dieselben Adapter und Ausführungsprüfungen wie der Qwen-Weg.
Wenn ein korrektes JSON schon falsch wirkt, liegt der Fehler hinter der
Sprachinterpretation. Warping-Aufträge werden hier heruntergeladen und über
die bestehende Warping-Anwendung/CLI angewendet; der neue Bereich dupliziert
deren Bild- und Dialogzustand nicht.

Auch ohne Browser prüfen:

```powershell
.venv/Scripts/python.exe -m src.face_actions --json face_action.json
.venv/Scripts/python.exe -m src.face_actions --schema
```

### C: Echter Qwen-Sprachtest, später auf GPU

[`notebooks/appearance/face_actions_qwen.ipynb`](../../notebooks/appearance/face_actions_qwen.ipynb)
in einer getrennten Qwen-GPU-Laufzeit ausführen. Die Modellzelle kann bereits
geladene passende Qwen-Gewichte wiederverwenden. Der Textvergleich braucht
weder Bilder noch Tunnel. **Alle ausführen** startet standardmäßig keinen
externen Browserdienst (`START_BROWSER_SERVICE=False`).

Die festen Fälle und Sollwerte stehen in [cases.json](cases.json): 14 Bearbeitungen
und sechs Kontrollfälle für Mehrdeutigkeit, Mehrfachwunsch, Negation, nicht
unterstützte Änderung und Hilfe. Der Bericht speichert jede tatsächliche
Rohantwort, Prompt-/Fallhash, Modellrevision, Parameter, Laufzeit und GPU-Speicher.
Abgebrochene Läufe bleiben als Teilbericht erkennbar. Ein Testdouble wird nicht
als echter Qwen-Erfolg akzeptiert.

```powershell
.venv/Scripts/python.exe -m src.face_actions.check --review PFAD_ZUM_BERICHT.json
```

Die lokale Nachprüfung berechnet die Quote aus den Rohantworten erneut und
vertraut nicht nur dem heruntergeladenen Summenfeld. Ziel: **mindestens 18/20**;
keine Bearbeitung bei den Fällen, die Hilfe, Rückfrage oder Nichtänderung
erwarten. Formatfehler zählen als Fehler und bleiben nicht ausführbar.

Seit v1.1 nennt der Bericht abweichende Felder und zusätzlich die Anzahl gleicher
Werkzeugaufträge. Unterschiedliche Intensitäten bei Bartentfernung können
denselben Adapterplan ergeben. Sie bleiben im strengen Vergleich Fehler;
die Zusatzdiagnose ändert weder die Quote noch das Ziel von 18/20.
Schema und Validator werden zusätzlich zum Prompt getrennt gehasht.

Optional `START_BROWSER_SERVICE=True` setzen und die beiden Dienst-/Tunnelzellen
ausführen. Qwen-Adresse und Qwen-Code im vierten Browserbereich eintragen.
Der Dienst ist ausschließlich für Text; Interpretation verändert noch kein Bild.
Rohantwort und validierter Werkzeugplan werden getrennt angezeigt.

## Fehler eingrenzen

| Beobachtung | Zuerst prüfen |
|---|---|
| Text wird falsch verstanden, manuell eingefügtes JSON funktioniert | Qwen-Rohantwort, Prompt, Sprachfälle |
| JSON stimmt, numerische Parameter oder SDXL-Beschreibung nicht | `plans.py`, angezeigter Werkzeugplan |
| Parameter stimmen, falsche Fläche wird verändert | Segmentierung, Maskenzweck, Pinsel, Maskenhash |
| Maske stimmt, Bart sieht unpassend aus | tatsächlicher SDXL-Lauf, Seed, Beschreibung, Auflösung |
| Kein Auftrag startet | Statusmeldung, Maskenbestätigung, Bildrevision, getrennte Dienstverbindungen |

Implementierung: `contract.py` (Vertrag), `prompt.py` (Sprachauftrag), `plans.py`
(Werkzeugadapter), `http_service.py`/`remote.py` (Texttransport), `check.py`
(Auswertung), `prepare_colab.py` (reproduzierbares Notebook).
[GPU-Entscheidung und Messung](GPU_BETRIEB.md),
[verbindlicher Umfang bis Sonntag](../../docs/PROTOTYPE_BIS_SONNTAG.md).

## Tatsächlich ausgeführte Softwareprüfungen

158 automatisierte Tests bestanden (4. Dezember): Vertrags-/Adapter-/HTTP- und
Maskenfreigabeprüfungen sowie bestehende Appearance-, Segmentierungs-, Dialog-,
Browser-, Notebook-, Warping-Import- und Hilfetests. Ein kontrollierter
Sprachtestadapter prüft nur die Auswertungslogik; dessen Bericht wird ausdrücklich
nicht als echter Qwen-Erfolg akzeptiert.

Ein echter Headless-Edge-Lauf prüfte JSON vor Bildauswahl, Textdienstverbindung
mit ersetzter Sprachinferenz, echte YOLO-Erkennung auf `05555` und `05333`,
gesperrte ungeprüfte Aktionen, Verfall der Bestätigung nach Pinseländerung sowie
echte MediaPipe-Irismasken. Der validierte JSON-Farbauftrag änderte 2.734 Pixel;
außerhalb der Maske blieb das Bild exakt gleich. JSON-/Bilddownloads, Rohantwort,
Werkzeugparameter und mobile Darstellung funktionierten ohne JavaScript-Fehler.
Canvas-Auslesen und Canvas-Export waren dabei absichtlich gesperrt.

Temporäre Diagnoseartefakte liegen unter `.cache/browser-check/actions-review-*`.
Neue neuronale Qwen-Antworten und neue SDXL-Bildqualität wurden damit nicht gemessen.

```powershell
.venv/Scripts/python.exe -m unittest tests.test_detection_review tests.test_face_actions
```
