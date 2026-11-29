# Automatische Maske direkt auf Farbe anwenden

Stand: 29. November 2026, Branch `feature/appearance-inpainting`.

## Gemeldeter Fehler und Befund

Nach automatischer Maskenbestimmung schlug „Farbe anwenden“ mit
„Schwarz-weiße oder graue Maske auswählen; keine farbige Vorschau.“ fehl.
Ein Download der Maske ist für die Bearbeitung nicht erforderlich.

Die gespeicherte automatische Maske ist ein korrektes PNG im Modus L. Es war
noch kein Ergebnis gespeichert. Bisher wurde die Maske nach dem Laden in ein
Browser-Canvas übertragen, dort editiert und über `toDataURL` als RGBA-PNG
zurückgegeben. Der Server verlangte bei diesem Format exakt gleiche RGB-Kanäle.
Die Fehlermeldung belegt, dass diese Gleichheit bei der übertragenen Maske
verletzt war. Welche Browserfunktion den konkreten Farbversatz verursacht hat,
ist anhand dieser Meldung nicht feststellbar. Farbverwaltung oder Veränderungen
beim Canvas-Auslesen sind mögliche Ursachen, keine bestätigte Browserdiagnose.

Die Eingabe einer Bildbearbeitung darf nicht von der Farbdarstellung ihrer
Vorschau abhängen. Deshalb wird die Maskenübertragung geändert, statt die
Prüfung beliebiger farbiger PNG-Dateien aufzuweichen.

## Änderung

- Die maßgebliche Maske liegt im Client als `Uint8Array` mit genau einem
  Graustufenwert pro Pixel. Automatische Masken kommen direkt vom Server als
  `gray8`-Daten. Pinsel und Radierer bearbeiten diese Werte unmittelbar.
- Die Canvas-Vorschau zeigt Arbeitsbild und rote Überlagerung an. Weder
  `getImageData` noch `toDataURL` werden für die Maskenverarbeitung benötigt.
  Das Ein-/Ausblenden der Vorschau verändert keine Maskenwerte.
- Farbkorrektur und Inpainting-Export erhalten dieselben Graustufenbytes.
  Format, Größe und Byteanzahl werden geprüft. Weiche Ränder bleiben erhalten;
  Pixel mit Maskenwert null werden nicht versehentlich eingefärbt.
- Optionaler Masken-Download erzeugt ein echtes L-PNG auf dem Server.
  Auch der PNG-Import wird auf dem Server validiert und in direkte
  Graustufenwerte überführt. Farbige Vorschauen werden weiterhin abgewiesen.
- Direkt beim Anwenden-Button stehen Maskenbereitschaft, Pixelzahl, Fortschritt
  und Fehlermeldungen. Ohne Maske ist die Farbkorrektur deaktiviert. Eine
  erfolgreiche Neutralstellung meldet ausdrücklich „Keine Pixel verändert“.
- Beim Laden der automatischen Maskendaten bleiben die Steuerelemente gesperrt.
  Netzwerkaufrufe erhalten ein Timeout, statt ohne Rückmeldung zu hängen.
- Das eigenständige Inpainting-Notebook wurde mit dem aktuellen gemeinsamen
  Codebundle neu erzeugt. Das Bildmodell selbst wurde nicht geändert.

## Prüfung

**18 gezielte Tests bestanden** (`tests.test_appearance` und
`tests.test_appearance_inpainting`). Neue Fälle prüfen bytegenaue Übertragung
einschließlich weicher Werte, ungültige Abmessungen/Byteanzahl und die explizite
Rückmeldung bei unveränderter Ausgabe. Die HTTP-Prüfung umfasst automatisch
erzeugte Maske → direkte Daten → Farbkorrektur sowie L-PNG-Download und Import.

Ein echter Headless-Edge-Lauf verwendete eine temporäre Kopie des vorhandenen
1024×1024-Bildes und seiner gespeicherten automatischen Maske. Canvas-Export
und Canvas-Auslesen wurden absichtlich blockiert. Trotzdem funktionierten:

1. Automatische Maske ohne Download direkt auf Farbe anwenden: **2.785 Pixel
   verändert**, Maskenbytes exakt gleich, außerhalb der Maske unverändert.
2. Vorschau ein-/ausblenden, optionales L-PNG herunterladen und erneut importieren.
3. Neutralstellung mit sichtbarer Rückmeldung, Pinsel und Fehlermeldung direkt
   neben dem Button. Keine JavaScript-Fehler.

Der Blockiertest prüft Robustheit gegen Canvas-Ausleseprobleme. Er behauptet
nicht, den konkreten Browser des Nutzers oder dessen Einstellungen zu kennen.
Die Originaldateien im bestehenden Workspace wurden nicht verändert; die
Prüfung verwendete einen temporären Server und temporäre Ergebnisse.

## Update anwenden

Den laufenden Appearance-Server mit `Strg+C` beenden und neu starten:

```powershell
.venv/Scripts/python.exe -m src.appearance
```

Die Seite auf Port 8766 mit `Strg+F5` neu laden, Bild auswählen, Maske bestimmen
und Farbe direkt anwenden. Der Server muss neu gestartet werden, weil die neue
Maskenübertragung zusätzliche Endpunkte verwendet. Herunterladen bleibt optional.
