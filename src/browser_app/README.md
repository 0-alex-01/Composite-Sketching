# Browser-Testoberfläche für Textbearbeitung und manuelles Warping

Stand: 25. November 2026. Entwicklung im bereits ausgewählten Branch `ui`.

## Lokal starten

Im Projektordner:

```powershell
.venv/Scripts/python.exe -m src.browser_app
```

Der Browser öffnet `http://127.0.0.1:8765`. Falls nicht, diese Adresse selbst
aufrufen. Der Starter verwendet automatisch die bereits eingerichtete Umgebung
`src/landmarks/.venv`, damit MediaPipe nicht in der Hauptumgebung installiert
werden muss. Es gibt keine zusätzlichen Web-Paketabhängigkeiten, keinen
Frontend-Build und keinen Node-Start. HTTP-Server und Auftragsverwaltung verwenden
die Python-Standardbibliothek. Oberfläche: HTML, CSS und JavaScript.

Falls die Landmarkenumgebung noch fehlt:

```powershell
.venv/Scripts/python.exe -m src.landmarks.setup
```

Diese bestehende Einrichtung installiert MediaPipe und lädt dessen offizielles
Modell. Danach erneut den Browserstarter verwenden. Ohne Starter direkt
`server.py` auszuführen umgeht die Auswahl der Landmarkenumgebung.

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
- Beide teilen das hochgeladene Original, zeigen aber jeweils ihr eigenes letztes
  Ergebnis. Seitenwechsel ist ohne neues Laden des Modells oder Bildes möglich.
- Jede Änderung bezieht sich auf das Original. Es gibt keinen kumulativen Dialog.
- **Mit diesen Werten manuell untersuchen** übernimmt die tatsächlich angeforderten
  Parameter und die ausgewählten Bildseiten. Danach sind beliebige temporäre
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

**46 automatisierte Tests bestehen**, davon neun neue Browser-/Diensttests.
Sie prüfen vollständigen HTTP-Upload → Textdienstvertrag → echte synthetische
Verformung → Differenz → ZIP; Übernahme derselben Parameter in manuelles
Warping mit identischem Differenzergebnis; Neutralstellung; ungültige Werte;
Bildbindung importierter Annotationen; Doppelklickschutz; Dienstauthentifizierung;
Text-only-Vertrag und das eigenständige Notebook. GPU-Antworten sind dabei
kontrolliert ersetzt.
Ein zusätzlicher Test prüft, dass nach einer erfolgreichen Bearbeitung eine
Rückfrage ihre eigene Rohantwort offenlegt und das vorherige Bild erhält.

Zusätzlich lief ein echter Headless-Edge-Browsertest mit dem Bild `05333.png`,
echtem MediaPipe und echtem Warping: Upload, alle drei Bildansichten,
Nasenbreitenparameter, Übernahme in die manuelle Seite, Regleränderung,
ZIP-Download und Übernahme eines einzelnen bildrechten Auges. Keine
JavaScript-Fehler. Desktop und mobile Darstellung wurden als temporäre
Screenshots im Cache geprüft. Playwright wurde ausschließlich als Testwerkzeug
im Cache installiert und ist keine Anwendungsabhängigkeit. Die Inferenz war
auch dort kontrolliert ersetzt; keine neue Modellqualitätsmessung.

**Noch nicht live geprüft:** der öffentliche Tunnel aus einer neuen Colab-GPU-
Sitzung bis zum lokalen Browser. Das Modell-/Quantisierungsladen wird aus der
bereits getesteten Colab-Anbindung wiederverwendet. Tunnel und Colab können
aus dieser lokalen Umgebung nicht als laufende GPU-Sitzung verifiziert werden.

Tests / Notebook neu erzeugen:

```powershell
.venv/Scripts/python.exe -m unittest tests.test_browser_app tests.test_edit_demo tests.test_instruction_bridge tests.test_llm_edit tests.test_semantic_llm
.venv/Scripts/python.exe -m src.browser_app.prepare_colab
```
