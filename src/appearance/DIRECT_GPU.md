# SDXL direkt aus dem Browser testen

Stand: 30. November 2026, Branch `feature/appearance-inpainting`. Der Hauptbranch
bleibt unangetastet. Keine LLM-/Dialogänderung und kein kostenpflichtiger Modell-API-Key.

## Startanleitung

1. Laufenden lokalen Appearance-Server mit `Strg+C` beenden und neu starten:

   ```powershell
   .venv/Scripts/python.exe -m src.appearance
   ```

2. `http://127.0.0.1:8766` öffnen und mit `Strg+F5` neu laden. Im Inpainting-Panel
   **Notebook für die direkte Browserverbindung** herunterladen. Alternativ:
   [`appearance_gpu_service.ipynb`](../../notebooks/appearance/appearance_gpu_service.ipynb).
3. Dieses Notebook in einer geeigneten Colab-GPU-Laufzeit öffnen, getrennt von Qwen.
   Installation, Quellpaket, Modellladen, Dienststart und Tunnel-Zelle ausführen.
   Ein Git-Checkout oder manueller Bild-/ZIP-Upload ist nicht erforderlich.
4. **SDXL wird einmal geladen.** Beim ersten Mal können Download und Laden mehrere
   Minuten dauern. Die Tunnel-Zelle zeigt anschließend **Dienst-Adresse** und
   **Verbindungscode**. Beide lokal unter **GPU-Dienst verbinden** eintragen und
   **Verbindung prüfen** drücken. Das geht bereits vor der Bildauswahl.
5. Lokal ein Bild hochladen und eine Aufgabe auswählen. Für **Schnurrbart hinzufügen**
   wird der Erstellungsmodus für die Bearbeitungsfläche vorausgewählt. Oben die
   Fläche erstellen, prüfen und gegebenenfalls zeichnen/radieren. Für Entfernung
   vorhandenen Bart erkennen; bei Frisuren die gesamte gewünschte Fläche markieren.
6. Beschreibung und Negativbeschreibung, Seed, Schritte, Auflösung, Stärke und
   Textbindung einstellen. **Bearbeitung starten** drücken.
7. Der Fortschritt steht direkt am Inpainting-Panel. Nach Fertigstellung erscheinen
   Original, Ergebnis und Differenz automatisch oben; die Seite scrollt zum Ergebnis.
   Ergebnis/ZIP herunterladen oder bewusst als Arbeitsbild übernehmen.
8. Für weitere Versuche nur im Browser weiterarbeiten. Dasselbe SDXL bleibt geladen.
   Ohne Übernahme wird vom bisherigen Arbeitsbild gerechnet; mit Übernahme startet
   die nächste Bearbeitung vom Ergebnis und benötigt eine neue Maske.

Bild und Maske werden erst beim Klick auf **Bearbeitung starten** an den verbundenen
GPU-Dienst geschickt. Eine Maskenerkennung allein bleibt lokal. Der zufällige Code
ist ein Zugangscode für die eigene Laufzeit, kein kostenpflichtiger API-Schlüssel.

**Colab-Betrieb:** Kostenlose verwaltete Laufzeiten schränken primäre Nutzung über
externe Weboberflächen ein. Für diesen Browserweg eine dafür geeignete Laufzeit
verwenden; keine dauerhaft verfügbare GPU voraussetzen. Siehe
[Colab-FAQ](https://research.google.com/colaboratory/faq.html). Der vorhandene
manuelle Notebook-/ZIP-Weg bleibt unter **Alternativ: manueller ZIP-Austausch**
erreichbar. Es werden keine Beschränkungen der Laufzeit umgangen.

## Verbindung und erneutes Ausführen

**Cloudflare-Fehler `quick tunnel provisioning failed with status 429`:** Der
Tunnel-Anbieter begrenzt die Erstellung. Aus dieser Meldung lässt sich weder die
genaue Ursache noch eine verlässliche Wartezeit ablesen. Das ist kein SDXL- oder
GPU-Speicherfehler. Keine schnellen Wiederholungen und kein Neustart der GPU-
Laufzeit: später erneut versuchen oder im aktualisierten Notebook die Tunnel-
Zelle auf `TUNNEL_PROVIDER = 'ngrok'` setzen. Die Fehlererkennung wartet bei diesem
Fall nicht mehr 35 Sekunden auf eine unmögliche Adresse und startet nicht erneut.

ngrok ist optional und erfordert ein eigenes Konto mit persönlichem
[ngrok-Authtoken](https://dashboard.ngrok.com/get-started/your-authtoken).
Dieser wird maskiert eingegeben; er ist **nicht** der GPU-Verbindungscode und
gehört nicht in den Chat. Das [Free-Angebot](https://ngrok.com/docs/pricing-limits/free-plan-limits)
hat eigene Kontingente. Kein kostenpflichtiger Tarif wird automatisch gebucht.
Die Daten werden bei Auswahl von ngrok durch dessen Tunnel statt Cloudflare
übertragen. Der GPU-Dienst erfordert weiterhin seinen eigenen Verbindungscode.

Für ein bereits geladenes **altes** Notebook lässt sich die Verbindung ohne
Quellpaketwechsel oder erneutes Modellladen in einer neuen Colab-Zelle herstellen:

```python
import subprocess, sys, getpass
from pathlib import Path
from types import SimpleNamespace
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'pyngrok==9.1.5'], check=True)
from pyngrok import ngrok, conf

if globals().get('gpu_tunnel') is not None:
    gpu_tunnel.stop()
folder = Path('/content/appearance_ngrok')
folder.mkdir(exist_ok=True)
cfg = conf.PyngrokConfig(
    ngrok_path=str(folder / 'ngrok'), config_path=str(folder / 'ngrok.yml'),
    config_version='2', auth_token=getpass.getpass('Persönlichen ngrok-Authtoken eingeben: '))
tunnel = ngrok.connect(gpu_server.server_port, 'http', pyngrok_config=cfg,
                      bind_tls=True, inspect=False)
gpu_tunnel = SimpleNamespace(url=tunnel.public_url,
    stop=lambda: ngrok.disconnect(tunnel.public_url, pyngrok_config=cfg))
print('Dienst-Adresse:', gpu_tunnel.url)
print('Verbindungscode:', gpu_code)
```

Die dabei ausgegebenen Dienstwerte lokal verbinden. SDXL und `gpu_server` werden
von dieser Zelle nicht neu geladen. Im aktualisierten Notebook ist diese Auswahl
bereits eingebaut. Der Helfer verwendet eine eigene ngrok-Konfiguration und einen
eigenen Agentpfad; er verändert keine globalen ngrok-Einstellungen. Die Verbindung
wird per HTTPS erstellt und die Request-Inspektion deaktiviert.

- Nach neuem Tunnel ändert sich die Adresse; lokal erneut verbinden. Nur die
  Tunnel-Zelle erneut ausführen lädt das Modell nicht neu.
- Nach erneutem Dienststart kann sich der Code ändern. Adresse und Code stammen
  aus dem **SDXL-Notebook**, nicht aus dem bisherigen Qwen-Notebook. Ein falscher
  Dienst wird am Protokoll und Modellnamen erkannt.
- Für ein aktualisiertes Notebook Installation/Quellpaket/Modell/Dienst erneut
  ausführen. Die bisherige Appearance-SDXL-Pipeline wird wiederverwendet, wenn
  sie noch in derselben Laufzeit liegt. Ein laufender Auftrag muss vorher enden.
- **Trennen** entfernt die Verbindung aus dem lokalen Serverprozess. Der Dienst
  in Colab läuft weiter, bis er dort beendet wird. Nach Browserneuladen kann
  dieselbe lokale Serversitzung weiterverwendet werden; nach lokalem Serverneustart
  erneut verbinden. Der Browser speichert keinen Code in `localStorage`.
- Zum Beenden in Colab eine neue Zelle ausführen:

  ```python
  gpu_tunnel.stop()
  gpu_server.shutdown()
  gpu_server.server_close()
  gpu_worker.close()
  ```

Für eine eigene CUDA-GPU auf demselben Rechner ist kein Tunnel nötig:

```powershell
.venv/Scripts/python.exe -m src.appearance.gpu_service --port 8788
```

Danach die ausgegebene lokale HTTP-Adresse und den Code verbinden. Der Befehl
lädt das Modell ausdrücklich auf diesem Rechner und erfordert CUDA. Andere
GPU-Hosts können denselben Dienst hinter einer eigenen HTTPS-Verbindung betreiben.

## Architektur und Entscheidungen

```text
Browser: Bild / Masken-Bytearray / Beschreibung / Parameter
    → lokaler Appearance-Server: validierter Auftrag, Bildrevision und Pixel-Hashes
    → HTTPS + Verbindungscode: GPU-Auftrag anlegen
    ← kurze Statusabfragen mit tatsächlichen Diffusionsschritten
    ← Ergebnis automatisch herunterladen
    → lokal: Auftrag, Bildbindung, Maske und Pixelschutz prüfen
    → Original / Ergebnis / Differenz / Downloads
```

- `gpu_service.py` bietet einen authentifizierten, asynchronen Einzelplatzdienst.
  `POST /jobs` nimmt einen größenbegrenzten Bildauftrag an, `GET /jobs/<id>` liefert
  den Fortschritt und `GET /jobs/<id>/result` das fertige Ergebnis. Auch `/health`
  erfordert den Code. Es gibt keine frei wählbaren Dateipfade oder Modellnamen.
- Der bestehende Bild-/Maskenvertrag wird intern als kleines ZIP automatisch
  übertragen. Das erhält die geprüfte Bindung und braucht keine zusätzliche
  Multipart-Bibliothek. Der Nutzer muss keine ZIP-Datei übertragen oder importieren.
- Ein einzelner GPU-Worker verhindert parallele Modellaufrufe und doppelte
  Speicherbelegung. Ein weiterer Auftrag wird verständlich abgewiesen. Die lokalen
  Bearbeitungsregler sind während eines Auftrags gesperrt.
- `SdxlInpainter` verwendet weiterhin
  `diffusers/stable-diffusion-xl-1.0-inpainting-0.1`, CPU-Offloading und VAE-Tiling.
  Ein optionaler [Diffusers-Schrittcallback](https://huggingface.co/docs/diffusers/using-diffusers/callback)
  meldet die tatsächlichen Schritte. Durch Stärke 0,99 können beispielsweise
  24 ausgeführte Schritte statt 25 angeforderter Schritte angezeigt werden.
- `remote_inpainting.py` benutzt kurze Übertragungen und Statusabfragen statt
  einer minutenlang offenen Generierungsanfrage. Der Browser spricht ausschließlich
  mit dem lokalen Backend. Lange Inferenz kollidiert daher nicht mit seinem
  20-Sekunden-Anfragelimit. Der Gesamtauftrag hat ein Limit von 30 Minuten.
- Der lokale Importpfad ist für manuelle und direkte Ergebnisse gemeinsam.
  Direkt übertragene Ergebnisse müssen zusätzlich exakt zum **gesendeten**
  Auftrag passen: Modell, Operation, Prompt, Negativprompt, Parameter und Pixel-Hashes.
  Ein gültiges Ergebnis eines anderen Auftrags wird nicht übernommen.
- Außerhalb der tatsächlichen, gegebenenfalls weichen Maske müssen RGB-Pixel
  exakt erhalten bleiben. Geprüft wird erneut lokal, unabhängig vom GPU-Dienst.
  Übernahme und Zurücksetzen erfolgen weiter ausdrücklich durch den Nutzer.
- Zugangscodes bleiben im lokalen Serverprozess und werden nach erfolgreichem
  Verbinden aus dem Eingabefeld entfernt. Keine Speicherung in Artefakten,
  `localStorage` oder Notebook-Ausgaben im Repository. Umleitungen werden nicht
  verfolgt, damit der Code nicht an einen anderen Host weitergereicht wird.
- `gpu_tunnel.py` verwendet einen temporären
  [Cloudflare Quick Tunnel](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/).
  Version `2026.11.2`, Linux-amd64, SHA-256
  `56f13335143ec0e22772963290683a84a04114a35ec64cbc794a4d39ff9bb8cf`.
  Die Datei wird vor Ausführung gegen Größe und Hash geprüft. Quick Tunnels sind
  für Entwicklung/Tests, haben keine Verfügbarkeitsgarantie und ändern ihre Adresse.
  Als manuell wählbare Alternative steht `start_ngrok` mit `pyngrok==9.1.5` bereit;
  es gibt keinen automatischen Anbieterwechsel. Der lokale HTTP-Client sendet den
  von ngrok dokumentierten Header gegen die HTML-Zwischenseite. Bearer-Authentifizierung
  und Redirect-Schutz bleiben erhalten.

## Diagnose und Grenzen

- **Falscher Code / falscher Dienst:** Adresse und Code erneut aus der letzten
  Tunnel-Zelle dieses SDXL-Notebooks übernehmen und verbinden.
- **Keine Maske:** Zeichnen oder automatische Maske erstellen. Ein Download ist
  nicht nötig; die tatsächlichen `gray8`-Werte werden direkt übertragen.
- **GPU beschäftigt:** Laufenden Auftrag abwarten. Ein zweiter Browser oder ein
  früherer, lokal abgebrochener Auftrag kann dieselbe GPU noch belegen.
- **Speichermangel:** Andere GPU-Modelle nicht parallel laden, 512/768 Pixel testen.
- **Verbindung unterbrochen:** Notebook und Tunnel prüfen. Der Auftrag wird nicht
  automatisch erneut eingereicht, um doppelte Generierung zu vermeiden. Eine
  bereits laufende GPU-Bearbeitung kann trotz Verbindungsabbruch weiterlaufen.
- **Große Bilder:** Eingangs- und Ergebnisübertragung sind auf jeweils 20 MB
  begrenzt. Für diese Oberfläche vorzugsweise Ausgangsbilder um 1024 Pixel verwenden;
  die Auflösungswahl verkleinert nur die Inferenz, nicht den hochgeladenen Original-
  oder Ergebnisdatensatz. Bei Größenfehlern das Ausgangsbild verkleinern.
- **Noch kein Abbruchknopf:** Warten oder Laufzeit beenden. Ein hartes Beenden kann
  einen laufenden Auftrag verlieren. Ein Timeout startet ihn nicht automatisch neu.

Lokal liegen direkte Eingaben unter
`.cache/appearance/<Bild-ID>/requests/<Auftrags-ID>/request.zip`, fertige Ergebnisse
wie bisher unter `runs/<Lauf-ID>/`. Der Auftrag enthält außerdem Transportart,
Modellinformationen, Bildrevision und Maskenherkunft, jedoch keinen Zugangscode.
Die GPU-Laufzeit speichert Aufträge unter `/content/appearance_gpu_jobs/`.
Es gibt keine automatische Dateibereinigung. Das ist ein lokaler Forschungs-
und Testprototyp, kein öffentlicher Mehrbenutzerdienst.

## Validierung

```powershell
.venv/Scripts/python.exe -m unittest tests.test_appearance_gpu tests.test_appearance tests.test_appearance_inpainting tests.test_beard_segmentation
```

44 Tests bestanden: 14 neue Transport-/GPU-Diensttests plus 30 bestehende Tests.
Die neuen Tests benutzen echte HTTP-Verbindungen und echte Bilder, Archive,
Masken, Hashprüfungen und Ergebnisdateien. Ausschließlich das neuronale
Diffusionsmodell wird durch eine kontrollierte Pipeline ersetzt. Geprüft sind
u. a. Zugangscode, Redirect-Schutz, ungültige/zu große Aufträge, belegte GPU,
Fortschrittscallback, Pipeline-Wiederverwendung, kein automatischer Wiederholungs-
auftrag, Verbindungswechsel, fremde Parameter, veränderte geschützte Pixel sowie
vollständige und kompilierbare Notebook-Quellen ohne gespeicherte Ausgaben.

Ein echter Headless-Edge-Lauf testete zusätzlich Verbinden vor Bildauswahl,
falschen/richtigen Code, echte MediaPipe-Flächenerstellung auf dem bereitgestellten
bartlosen Bild, direkten HTTP-Auftrag mit sichtbaren Schritten, alle drei
Bildansichten, Negativbeschreibung/Seed, exakte Maskenübertragung, Downloads,
ZIP-Fallback, zweiten Auftrag mit derselben Pipeline, Ergebnisübernahme,
Trennen und mobile Breite. Canvas-Auslesen/-Export war absichtlich blockiert;
keine JavaScript-Fehler. 17.480 Pixel wurden durch die **simulierte** Pipeline
verändert, außerhalb der Maske blieb alles exakt identisch.

Auf diesem Rechner ist CUDA nicht verfügbar. Ein echter SDXL-Lauf über den
neuen Dienst sowie ein externer Colab-/Cloudflare-Tunnel konnten hier nicht
ausgeführt werden. Die Tests belegen den lokalen Übertragungs- und Prüfablauf,
keine neue Aussage zur Bildqualität oder GPU-Laufzeit. Diese Prüfung erfolgt
beim anschließenden Einsatz des vorbereiteten Notebooks.

Ergänzende Tunnelprüfung nach dem gemeldeten Cloudflare-429: Sechs neue Tests
prüfen den sofortigen Abbruch ohne Wiederholung, frühzeitiges Prozessende,
erfolgreiche Adresserkennung, isolierte ngrok-Konfiguration, HTTPS/Inspektion,
keine Tokenübernahme in Fehlermeldungen und den ngrok-HTTP-Header. Zusammen mit
den 14 GPU-Transporttests bestehen 20 gezielte Tests. Die Tunnel-Prozesse und
ngrok-Aufrufe werden dabei kontrolliert simuliert; ein echter ngrok-Tunnel kann
hier ohne persönliches Konto/Authtoken nicht geprüft werden.

```powershell
.venv/Scripts/python.exe -m unittest tests.test_gpu_tunnel tests.test_appearance_gpu
```

Notebooks reproduzierbar neu erzeugen:

```powershell
.venv/Scripts/python.exe -m src.appearance.prepare_colab
.venv/Scripts/python.exe -m src.appearance.prepare_gpu_colab
```
