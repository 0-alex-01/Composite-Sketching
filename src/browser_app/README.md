# Browser-Testoberfläche für Textbearbeitung und manuelles Warping

**Ergänzung vom 4. Dezember 2026:** Dritter Bereich
[Experimentierwerkstatt](../experimental_lab/README.md) im Branch
`feature/experimental-face-lab`. Korrigierbare Ohr-/Gesichtskonturen, Stirn mit
Haarsegmentierung, geschützte Haarverlängerung und drei Inpainting-Kandidaten.
Der Bereich wird auf demselben lokalen Server eingebettet; Textdialog und
manuelle Regler bleiben beim Wechsel erhalten. Sein Arbeitsbild ist unabhängig
und wird bewusst aus dem aktuellen Ergebnis kopiert. Kein neuer LLM-Dialog und
keine automatische Freigabe experimenteller Fähigkeiten.

Stand: 28. November 2026. Entwicklung im bereits ausgewählten Branch `ui`.

**Lippen-/Seitenfehler korrigiert:** Benannte Lippen lassen keine Seitenfrage
mehr zu; ein neuer vollständiger Wunsch verwirft alte Rückfragen auch bei
einem Inferenzfehler. `noch etwas mehr` übernimmt die letzte erfolgreiche
Anweisung als kleinen weiteren Schritt ohne erneuten LLM-Aufruf. Der Inspector
kennzeichnet diese Herkunft. Details, Gründe, Grenzen und Prüfnachweise:
[Dialogkorrektur vom 28. November](../llm_edit/DIALOG_FIX_2026-11-28.md).
**Neu: Hilfe zur Phantombildbearbeitung (Dialog v3.2).** „Was kann ich ändern?“
oder „Welche Möglichkeiten habe ich bei der Nase?“ liefert Möglichkeiten und
Beispiele aus dem vorhandenen Reglerkatalog. Der gleichnamige Button funktioniert
auch ohne Bild oder Colab. Hilfe verändert weder das Bild noch einen offenen
Wunsch. Details und Prüfgrenzen: [Hilfefunktion](../llm_edit/ASSISTANCE.md).

Der echte v3-Lauf bestand 9/13 Fälle; zwei direkte
Fehler blockierten zwei Folgetests. Die dabei sichtbare unerwünschte Übernahme
von `do_sample=True` ist behoben. Die wirksame Greedy-Konfiguration wird pro
Antwort geprüft und ausgegeben. Ein einzelnes Auge ohne Seite darf keine
Bearbeitung beider Augen auslösen. Die tatsächlichen Nutzerprotokolle zeigten weitere
semantische Fehler und eine wiederholte Achsenfrage. Die neue Übergabe verwendet
echte Gesprächsrollen, konkrete Modellfragen und gesperrte bereits beantwortete
Achsenfragen. Das Dienst-Notebook prüft 13 tatsächliche Dialogantworten und
zusätzlich drei Fälle zur Unterscheidung von Hilfe und Bearbeitungsbitten.
Eine neue Sprachqualität ist erst durch diesen Colab-Lauf nachgewiesen:
[Ursachen und Prüfgrenzen](../llm_edit/DIALOG_QUALITY_2026-11-28.md).

**Aktuell: iterativer Dialog.** Der gemeinsame Kern wurde im Branch `llm`
entwickelt und in `ui` übernommen. Textwünsche verändern jetzt das aktuelle
Ergebnis. Rückfragen behalten ihren offenen Wunsch; der Verlauf und Buttons für
Bildseite/Achse sind sichtbar. **Letzter Schritt zurück**, **Zum Original** und
**Offenen Wunsch abbrechen** benötigen keine neue Inferenz. Details zur
Implementierung: [Dialogvertrag](../llm_edit/DIALOG.md).

Zum Umstieg den lokalen Server neu starten und das aktualisierte
`browser_llm_service.ipynb` in Colab ausführen. Alte Dienste werden beim
Verbindungsaufbau abgewiesen: So kann die alte `semantic-v1`-Seitenregel nicht
unbemerkt weiterlaufen. Ein geladenes kompatibles Qwen3-14B wird vom Notebook
weiterverwendet. Ein bekanntes älteres Notebook-Bundle wird vorher abgelöst;
fremde Projektpfade werden weiterhin abgewiesen.

Beispiel: „Das Auge deutlich größer“ → Bildseite wählen → „Bildrechts“.
Oder „Oberlippe mittel schmaler“ → „Vertikal“ → „Noch etwas dünner“.
Die letzte Nachricht ist ein weiterer kleiner Schritt am bereits veränderten
Bild. Neue vollständige Wünsche dürfen einen anderen Gesichtsbereich betreffen.

## Lokal starten

Im Projektordner:

```powershell
.venv/Scripts/python.exe -m src.browser_app
```

Der Browser öffnet `http://127.0.0.1:8765`. Falls nicht, diese Adresse selbst
aufrufen. Der Browser bleibt in der Hauptumgebung `.venv`, in der FACER und die
optionale Bartsegmentierung installiert sind. Nur die MediaPipe-Erkennung läuft
bei Bedarf über einen Unterprozess in `src/landmarks/.venv`. Damit benötigt die
Hauptumgebung weiterhin kein MediaPipe. Es gibt keine zusätzlichen Web-Paketabhängigkeiten, keinen
Frontend-Build und keinen Node-Start. HTTP-Server und Auftragsverwaltung verwenden
die Python-Standardbibliothek. Oberfläche: HTML, CSS und JavaScript.

Die Experimentierwerkstatt benötigt SciPy für Masken und Konturen. Es gehört zu
den Hauptabhängigkeiten. Die zusätzliche Bartsegmentierung lässt sich dort
ergänzen:

```powershell
uv pip install --python .venv/Scripts/python.exe -r src/appearance/requirements-beard.txt
.venv/Scripts/python.exe -m src.browser_app
```

Der frühere automatische Wechsel des gesamten Browsers in die schlanke
Landmarkenumgebung verursachte `No module named 'facer'` und die irreführende
Meldung über eine fehlende Bartsegmentierung trotz vorhandener Hauptinstallation.
Dieser Wechsel wurde entfernt. Bestehende, explizit übergebene Testdetektoren
werden weiterhin unverändert verwendet.

Falls die Landmarkenumgebung noch fehlt:

```powershell
.venv/Scripts/python.exe -m src.landmarks.setup
```

Diese bestehende Einrichtung installiert MediaPipe und lädt dessen offizielles
Modell. Danach erneut den Browserstarter aus der Hauptumgebung verwenden.

Andere Startoptionen:

```powershell
.venv/Scripts/python.exe -m src.browser_app --port 8766 --no-browser
.venv/Scripts/python.exe -m src.browser_app --workspace .cache/meine_browser_tests
```

## Zuerst ohne LLM testen

1. Bild auswählen. Landmarken werden lokal einmal ermittelt. Die Anwendung
   erwartet genau ein erkennbares Gesicht; andernfalls erscheint ein Fehler.
2. **Manuelle Regler** öffnen. Nase und beispielsweise Gesamtbreite auswählen.
3. Regler loslassen: Bei aktiviertem **Nach Loslassen anwenden** startet ein
   einzelner Auftrag nach einer kurzen Bündelungsfrist. Alternativ diese Option
   abwählen und **Anwenden** drücken.
4. Original, Ergebnis und Differenz vergleichen. Gemeinsamen Zoom verwenden oder
   im Bild ziehen. **Änderung vergrößern** zentriert den veränderten Bildbereich.
5. PNG, Vergleich, Differenz oder komplettes Ergebnisarchiv herunterladen.

Die Differenz ist der absolute RGB-Pixelunterschied, standardmäßig vierfach
verstärkt und für die Anzeige auf 255 begrenzt. Schwarz bedeutet unverändert.
Der Verstärkungsregler verändert nur die Darstellung der gespeicherten
Vierfach-Differenz, nicht das Ergebnis. Bereits abgeschnittene Werte können
dadurch nicht rekonstruiert werden. Die Prozentzahl zählt Pixel, bei denen
mindestens ein Farbkanal anders ist; sie bewertet keine anatomische Qualität.

## Qwen3-14B in Colab verbinden

1. [browser_llm_service.ipynb](../../notebooks/browser_app/browser_llm_service.ipynb)
   in Google Colab hochladen.
2. GPU-Laufzeit wählen, **Alle ausführen**, Modellladen abwarten. Das Notebook
   enthält den benötigten Projektcode; keine zusätzliche Quell-ZIP nötig.
3. Colab zeigt eine **Dienst-Adresse** und einen zufälligen **Verbindungscode**.
4. Beides auf der lokalen Textseite unter **Colab verbinden** eintragen und
   **Verbindung prüfen** drücken.
5. Bild auswählen, beispielsweise „Nase mittel schmaler“ eingeben und anwenden.

Das Modell wird einmal geladen. Jede Anfrage überträgt ausschließlich Text an
den Colab-Dienst. Bilder, Landmarken und Warping bleiben auf dem Rechner.
Es gibt weder OpenAI-Schlüssel noch eine kostenpflichtige LLM-API-Anbindung.
Colab-Ressourcen und gegebenenfalls gewählte Colab-Tarife sind davon unabhängig.

Die Verbindung nutzt einen temporären
[Cloudflare Quick Tunnel](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/)
vom Colab-Rechner. Dafür lädt das Notebook den Linux-Client aus dem
[offiziellen Repository](https://github.com/cloudflare/cloudflared/releases).
Der Tunnel veröffentlicht nur den Textdienst mit eigener Bearer-Authentifizierung;
er veröffentlicht weder die lokale Browseroberfläche noch deren Bilddateien.
Die Textübertragung läuft über Cloudflare. Verbindungscode nicht weitergeben.
Er bleibt im Speicher und wird nicht in Ergebnisprotokolle geschrieben.

Der Tunnel benötigt keine Kontoeinrichtung, ist aber temporär. Nach Ende einer
Colab-Sitzung den Dienst neu starten und die neue Adresse samt Code verbinden.
Wenn nur die Tunnelzelle scheitert, reicht deren erneute Ausführung; kein neues
Modellladen nötig. Die lokale manuelle Seite funktioniert weiterhin ohne Colab.

## Was die beiden Seiten voneinander trennt

- `/text`: Prompt, LLM-Interpretation, feste Validierung und Zahlenzuordnung.
- `/manual`: sämtliche vorhandenen numerischen Regler für einen verfügbaren
  Bereich, ohne Sprachmodell. Bei Augen zusätzlich das vorhandene Iris-Verhalten.
- Beide teilen die Bildauswahl, besitzen aber getrennte Bearbeitungssitzungen.
  Die Textseite arbeitet kumulativ am aktuellen Bild; manuelle Regler arbeiten
  unabhängig an ihrer gewählten Referenz. Seitenwechsel lädt kein Modell neu.
- **Mit diesen Werten manuell untersuchen** übernimmt die tatsächlich angeforderten
  Parameter, die ausgewählten Bildseiten und das **tatsächliche Eingabebild
  dieses Schritts**. Dadurch wird ein Regler nicht versehentlich noch einmal auf
  ein bereits damit bearbeitetes Bild angewendet. Danach sind temporäre
  Regleränderungen möglich. Herkunft wird als `source_result` protokolliert.
  Globale Intensitätsstufen und Prompttexte werden dadurch nicht verändert.
- Neutralstellung ist ein gültiger manueller Vergleich: 0 veränderte Pixel sind
  dort ausdrücklich erlaubt. Ein LLM-Auftrag ohne wirksame Änderung wird wie
  bisher vom Runner abgelehnt.

Automatisch verfügbar sind Nase, Augen, Augenbrauen, Lippen, Oberlippe,
Unterlippe und Mund, sofern die Landmarkenprüfung gelingt. Alle zwölf bestehenden
Warping-Bereiche sind im manuellen Katalog enthalten. Für Ohren, Haare, Gesicht,
Hals und Kleidung muss zunächst eine passende bildgebundene `edit.json` aus
dem bisherigen Warping importiert werden. Fingerabdruck, Bildgröße und Geometrie
werden geprüft. Die neue Seite ersetzt nicht die bisherige manuelle Punktwahl;
sie bietet aktuell keinen Editor zum Zeichnen oder Verschieben der Landmarken.

## JSON → Regler → wirksame Geometrie

Der Inspektor zeigt getrennt:

1. LLM-Rohantwort und validierte Anweisung.
2. Ausgewählten semantischen Regler, Richtung, Intensität und alle drei
   Zahlenstufen. Bei Pixel-/Iriswerten ist die geometrische Umrechnung genannt.
3. Vollständige angeforderte Parametersätze mit Neutralwerten. Geänderte Werte
   sind hervorgehoben; unberührte Regler bleiben ausdrücklich sichtbar.
4. Warping-Metriken, Bewegungsfaktoren und `effective_geometry` mit tatsächlichen
   Zielpunkten bzw. Augenkonturen. Nicht jede geometrische Begrenzung lässt sich
   als einzelner neuer Reglerwert beschreiben. Deshalb werden keine scheinbar
   „tatsächlich verwendeten“ skalaren Reglerwerte erfunden.
5. Vollständiges Auftragsprotokoll und Fehler samt Traceback.

Bei „Nase schmaler“ ist zum Beispiel `width` verändert, `height` bleibt neutral.
Das sagt noch nicht, dass die Breitenfunktion den gewünschten visuellen Effekt
erzielt. Verformung, Interpolation und automatisch geschätzte Punkte können
weitere Nasenteile beeinflussen. Nasen-/Lippenmathematik und Intensitätsstufen
wurden für diese Oberfläche nicht verändert. Genau diese Ursachen lassen sich
jetzt durch identische LLM-/manuelle Parameter und Differenzbilder untersuchen.

## Architektur und Auftragsverarbeitung

```text
Browser (localhost)
  ├── /text ── lokales Backend ── HTTPS + Code ── Colab: Qwen3-14B
  │                  ← validiertes JSON / Rohantwort ←
  └── /manual ─────────────┐
                          ↓
           lokales Original + MediaPipe-Landmarken
                          ↓
             vorhandener Warping-Algorithmus
                          ↓
          PNG + Differenz + Parameter + Geometrie
```

| Datei | Zweck |
| --- | --- |
| `__main__.py` | Geeignete Python-Umgebung wählen und Anwendung starten |
| `server.py` | Lokale HTTP-Routen, Uploadgrenzen, Downloads und Aufträge |
| `workbench.py` | Sessions, manuelle Parameterprüfung, Warping, Ergebnisinspektion |
| `remote.py` | Austauschbarer Interpreter-Vertrag für den Colab-Textdienst |
| `colab_service.py` | Authentifizierte Health-/Text-Endpunkte um das geladene Modell |
| `prepare_colab.py` | Eigenständiges Notebook mit geprüftem Quellpaket erzeugen |
| `static/` | Oberfläche, Seitenwechsel, Bildvergleich und Inspektor |

LLM-Aufträge benutzen weiterhin `EditSession`, semantische Validierung,
`catalog.parameters` und den vorhandenen Runner. Manuelle Aufträge bauen die
gleichen Parameterklassen und rufen dieselben `warp_regions`/`warp_eyes` und
Speicherfunktionen auf. Es gibt keinen zweiten Warping-Solver und keine
Wortlisteninterpretation im Browser.

Bild- und Auftragskennungen sind getrennt. Pro Bild läuft höchstens eine
Bearbeitung, Colab akzeptiert höchstens eine Inferenz gleichzeitig. Aufträge
laufen in Hintergrundthreads; der Browser fragt Phase und Ergebnis ab.
Die Modellverbindung wird pro Auftrag festgehalten. Ein neuer Auftrag verändert
keine laufende Anfrage. LLM-Fehler und Rückfragen überschreiben das letzte
erfolgreiche Ergebnis nicht. Ein versehentlicher Doppelklick startet keine
zweite Bearbeitung desselben Bildes.

Der lokale Server bindet ausschließlich an `127.0.0.1`; Host und Origin werden
geprüft. Schreibende Browseranfragen benötigen einen eigenen Header. Es gibt
kein CORS-Freigeben für fremde Seiten, keine beliebigen Dateipfade zum Download
und kein Weiterreichen des Colab-Verbindungscodes bei HTTP-Weiterleitungen.

## Dateien und Grenzen des Prototyps

Standard: `.cache/browser_app/<Bildkennung>/`. Dort liegen Original,
Landmarken, Ergebnisse und Diagnoseprotokolle. Ergebnisordner enthalten
`result.png`, `original.png`, `comparison.png`, `difference.png`, `edit.json`,
`run.json`, `instruction.json` und bei Textaufträgen `llm_request.json`.
Ergebnis-ZIPs werden bei Bedarf erzeugt; Originale werden nicht überschrieben.
Bei Textschritten ist `original.png` die Eingabe **dieses Schritts**,
`uploaded_original.png` das unveränderte Upload-Bild und `dialogue.json` der
Gesprächsstand. `difference.png` vergleicht mit dem Upload-Original;
`step_difference.png` vergleicht mit der Eingabe dieses Schritts. Die Textseite
zeigt die gesamte Änderung, die manuelle Untersuchung die Änderung des Schritts.
Die Metriken enthalten beide Pixelzählungen. Beim Betrachten früherer Textschritte
ist Senden gesperrt, bis **Aktuellen Bildstand anzeigen** gewählt wird. Ein Klick
in die Ergebnisliste macht also keine Bearbeitung unbemerkt rückgängig.

**Diagnose-ZIP** funktioniert auch bei fehlgeschlagenem Auftrag. Sie enthält
Textwünsche und technische Protokolle, keine Bilder oder Verbindungscodes.

Die Anwendung ist eine lokale Testwerkstatt für eine Person. Bild-/Jobregister,
Verbindung und Browserhistorie liegen im Speicher; ein Serverneustart oder
vollständiges Neuladen der Browserseite erfordert eine neue Bildauswahl.
Gespeicherte Dateien bleiben im Workspace. Keine automatische Bereinigung,
kein Mehrbenutzerbetrieb, keine GPU-Warteschlange über mehrere Colab-Sitzungen.
Uploads sind auf 20 MB / 20 Millionen Pixel begrenzt. Große Bilder können die
CPU-Warping-Zeit deutlich erhöhen. Das Schließen des Browsers beendet einen
laufenden Auftrag nicht; `Strg+C` im Server beendet nach laufenden Aufträgen.

## Tatsächlich geprüft

**82 automatisierte Tests bestehen**, darunter sechs Hilfetests, 25 Dialogkerntests und 14
Browser-/Diensttests. Die aktuellen Regressionen sind im oben verlinkten
Korrekturbericht erklärt.
Sie prüfen vollständigen HTTP-Upload → Textdienstvertrag → echte synthetische
Verformung → Differenz → ZIP; Übernahme derselben Parameter in manuelles
Warping mit identischem Differenzergebnis; Neutralstellung; ungültige Werte;
Bildbindung importierter Annotationen; Doppelklickschutz; Dienstauthentifizierung;
Text-only-Vertrag und das eigenständige Notebook. GPU-Antworten sind dabei
kontrolliert ersetzt.
Ein zusätzlicher Test prüft, dass nach einer erfolgreichen Bearbeitung eine
Rückfrage ihre eigene Rohantwort offenlegt und das vorherige Bild erhält.
Die neuen Fälle prüfen insbesondere iteratives Warping am tatsächlichen
Vorgängerbild, Rückfragen, Undo/Reset/Abbruch, isolierte manuelle Referenzen und
das Abweisen eines veralteten Colab-Vertrags.

Zusätzlich lief ein echter Headless-Edge-Browsertest mit dem Bild `05333.png`,
echtem MediaPipe und echtem Warping: Upload, alle drei Bildansichten,
Nasenbreitenparameter, Übernahme in die manuelle Seite, Regleränderung,
ZIP-Download und Übernahme eines einzelnen bildrechten Auges. Keine
JavaScript-Fehler. Desktop und mobile Darstellung wurden als temporäre
Screenshots im Cache geprüft. Playwright wurde ausschließlich als Testwerkzeug
im Cache installiert und ist keine Anwendungsabhängigkeit. Die Inferenz war
auch dort kontrolliert ersetzt; keine neue Modellqualitätsmessung.
Ein weiterer vollständiger Browserlauf prüfte Seitenrückfrage → Bildrechts,
zwei aufeinanderfolgende Nasenänderungen, Undo und Reset ohne Inferenz,
Achsenrückfrage → Vertikal und einen weiteren Lippenschritt. Die manuelle
Wiederholung des zweiten Lippenschritts erzeugte vom passenden Eingabebild aus
identische Pixel zum Textdialog-Ergebnis; der Textdialog blieb dabei unverändert.
Historische Vorschau und Rückkehr zum aktuellen Bildstand wurden ebenfalls
geprüft. Zusätzlich wurde die echte `lm-format-enforcer`-Grammatik ohne GPU
ausgeführt: falsche/bearbeitete beide Seiten und eine erneute Seitenrückfrage
sind bei einer explizit benannten Seite ausgeschlossen. Die neue Produktiv-
Anfrage wurde mit dem vorhandenen Qwen-Tokenizer auf ungefähr 2.400 Tokens
gemessen, innerhalb des 4.096-Token-Kontexts. Längere Dialoge werden begrenzt.

**Echter v3-Modelllauf: 9/13. Für v3.2 fehlt die erneute GPU-Prüfung.**
Die korrigierten Generierungseinstellungen ändern die Versuchsbedingungen;
das nächste Ergebnis muss im aktualisierten Notebook ermittelt werden.

Tests / Notebook neu erzeugen:

```powershell
.venv/Scripts/python.exe -m unittest tests.test_assistance tests.test_dialogue tests.test_browser_app tests.test_edit_demo tests.test_instruction_bridge tests.test_llm_edit tests.test_semantic_llm
.venv/Scripts/python.exe -m src.browser_app.prepare_colab
```
