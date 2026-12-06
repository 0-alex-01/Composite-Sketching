# Experimentierwerkstatt: Geometrie, Masken und Seed-Auswahl

**Neu am 6. Dezember 2026:** [Masken- und Rohbildvergleich](DIAGNOSTIK_2026-12-06.md).
Aktuelle Maske oben, unveränderliche Ergebnismaske, native Modelleingaben/-ausgabe
und Rohbild/Endergebnis für alle drei Seeds. Für neue Rohbilder SDXL-Notebook
aktualisieren; die Bildgenerierung bleibt eine gesondert zu prüfende Fähigkeit.

**Korrektur vom 6. Dezember 2026:** [Laufzeit, Warping-Verzögerung und Brillen](FIXES_2026-12-06.md).
Der Browser bleibt jetzt in der Hauptumgebung; MediaPipe läuft bei Bedarf
separat. Brillen hinzufügen verwendet eine breitere Rahmenfläche mit geschützten
Augen und einen vergrößerten Modell-Ausschnitt. Beide SDXL-Notebooks erneuern.

Stand: 4. Dezember 2026. Arbeitsbranch `feature/experimental-face-lab`, von
`feature/appearance-validation-actions` abgezweigt. Vorherige uncommittierte
Arbeiten bleiben erhalten; `main` wird weder verändert noch zusammengeführt.

## Start und Bildstand

```powershell
.venv/Scripts/python.exe -m src.browser_app
```

Im bisherigen Browser auf **Experimentierwerkstatt** klicken. Alternativ direkt
`http://127.0.0.1:8765/lab` öffnen. Es läuft kein zusätzlicher lokaler Webserver.
Der bisherige Textbereich und die manuellen Regler bleiben erreichbar.
Der dritte Bereich ist im Browser eingebettet, damit beim Wechsel keine
vorhandene Unterhaltung oder Reglereinstellung verloren geht. Mit
**Aktuellen Bildstand neu ins Labor kopieren** kann eine neuere Referenz bewusst
übertragen werden; während eines Laborauftrags ist dieser Wechsel gesperrt.

Beim Wechsel aus Text/Reglern wird der dort angezeigte Ergebnisstand bzw. das
Uploadbild **als unabhängige Laborreferenz kopiert**. Das Labor verändert den
alten Dialog nicht. Es hat einen eigenen Bildzustand für seine Experimente;
es handelt sich noch nicht um die vollständige Migration aller drei Bereiche
auf eine gemeinsame Dialoghistorie. Im Labor teilen Geometrie, Farbe und
Inpainting dasselbe Arbeitsbild.

Ein Ergebnis ist zunächst eine Vorschau. **Ergebnis als Arbeitsbild übernehmen**
macht es zur Basis für den nächsten Schritt. **Zum Original** stellt die
Laborreferenz wieder her. Nach Übernahme/Reset müssen Konturen und Masken neu
bestimmt werden. Bestehende Kandidaten sind an Bildrevision, Bildhash und Maske
gebunden und können nicht auf ein inzwischen geändertes Bild angewendet werden.

Artefakte liegen unter `.cache/browser_app/experimental_lab/<Bild-ID>/`:
`runs/<Ergebnis-ID>/` enthält Bild, Maske, Differenzen, Parameter und ZIP;
`groups/<Gruppen-ID>/` enthält Seed-Anfragen und den Gruppenbericht mit Auswahl.
Verbindungscodes werden nicht in diese Berichte geschrieben.

## A: Ohrkonturen und Gesichtsform, lokal ohne GPU

1. **Kinn**, **Wangen**, **Stirn** oder **Ohren** wählen.
2. **Konturvorschlag erstellen**. MediaPipe bzw. FaRL werden bei Bedarf geladen;
   der erste CPU-Aufruf kann dauern. Danach werden Modelle und Detektionen für
   den aktuellen Bildstand wiederverwendet.
3. Die nummerierten Punkte im Bild prüfen. Punkte lassen sich ziehen oder als
   geordnetes JSON bearbeiten. Die Nummern entsprechen den Punktbezeichnungen.
4. **Genau diese Kontur geprüft** bestätigen. Jede Punktänderung entwertet die
   Bestätigung. Der Server prüft Punktzahl, Grenzen, Reihenfolge und Kontur erneut.
5. Regler ändern und **Warping als Vorschau** anwenden. Ergebnis/Differenz und
   die protokollierte wirksame Geometrie prüfen; erst danach übernehmen.

| Bereich | Vorschlag | Laborregler / Grenzen |
|---|---|---|
| Kinn | MediaPipe-Gesichtsoval | Kinnbreite 0,8–1,2; Länge ±0,08 und Versatz ±0,06 der Konturausdehnung |
| Wangen | MediaPipe-Gesichtsoval | Wangenbreite 0,85–1,15 |
| Stirn | Mesh plus tatsächlicher Kontakt Haar-/Gesichtsklasse | Stirnbreite 0,85–1,15; ohne brauchbaren Haaransatz keine automatische Ausführung |
| Ohren | FaRL-Klassen `lr`/`rr`, zusammenhängende sichtbare Komponenten | Größe, Breite, Höhe, Ausladung, Läppchenlänge, Abstand innerhalb bestehender Ohrgrenzen |

Es wird die bestehende Warping-Geometrie mit ihrer automatischen
Verzerrungsbegrenzung verwendet. Regler verändern gezielte Konturpunkte;
feststehende Punkte und geschützte Polygone für Augen, Nase und Mund begrenzen
die Interpolation. Der Einfluss ist weiterhin ein 2D-Verformungsfeld, keine
isolierte anatomische 3D-Veränderung. Bei starker Begrenzung ist die tatsächliche
Änderung schwächer als der angeforderte Wert; die Messwerte bleiben sichtbar.

**Ohren sind Konturvorschläge, keine neu trainierten Ohrlandmarken.** Die acht
Punkte werden entlang der segmentierten Kontur geschätzt. Tragus und
Läppchenansatz sind damit besonders prüfbedürftig. Ein verdecktes oder nicht
segmentiertes Ohr wird nicht gespiegelt oder erfunden. Eine sichtbare Seite
kann unabhängig bearbeitet werden; Bildseiten werden räumlich zugeordnet.

**Stirn:** Der obere Meshpunkt allein gilt nicht als Haaransatz. Für die drei
oberen Konturpunkte wird ein Haar-/Hautübergang oberhalb der Augenbrauen gesucht.
Fehlt ausreichender Kontakt, wird der Vorschlag abgelehnt. Die verwendete
Haar-Klasse kann als grüne Überlagerung aufgeklappt werden. Pony, kahle Köpfe,
Hüte und Haarbänder bleiben Grenzfälle. Manuell verschobene Punkte sind
ausdrückliche Korrekturen und keine nachträglich behauptete Detektion.

## B: Bildmerkmale und drei Seeds

Vorbereitete Experimente:

- Bart hinzufügen oder entfernen;
- Frisur neu gestalten;
- Haare verlängern mit Schutz der erkannten vorhandenen Haare;
- Augenbrauenhaare verlängern, optional nur eine Bildseite;
- Brille hinzufügen oder entfernen;
- Hut hinzufügen oder entfernen;
- eine dezente verheilte Narbe hinzufügen;
- ein selbst markiertes Merkmal entfernen.

Die Voreinstellungen sind editierbare englische Bildbeschreibungen und
Maskenwerkzeuge. Kein LLM entscheidet hier anhand deutscher Stichwörter. Die
Aufgaben erweitern den Produktionsvertrag von Qwen nicht automatisch.

### Direkter GPU-Weg

1. Experiment wählen, **Passende Maske vorbereiten**.
2. Im Maskeneditor die Fläche korrigieren. Für Hut, Narbe und freie Entfernung
   wird eine leere Maske vorbereitet: den gewünschten Ort selbst einzeichnen.
3. Maske prüfen und **Maske geprüft** bestätigen. Im Labor gilt das auch für
   selbst gezeichnete Masken. Pinseländerungen machen die Freigabe ungültig.
4. Unten im Inpainting-Bereich Prompt, Start-Seed und Parameter einstellen.
5. Den SDXL-Dienst mit dem aktualisierten
   [GPU-Notebook](../../notebooks/appearance/appearance_gpu_service.ipynb) verbinden.
6. **Drei Varianten generieren**. Zum Beispiel Start-Seed 42 → 42, 43, 44.
7. Kandidaten samt Vergleich/Differenz ansehen, **Diese Variante auswählen**.
   Oben erscheint die gewählte Vorschau. **Ergebnis als Arbeitsbild übernehmen**
   macht genau diese Variante zur neuen Basis.

Alle drei Aufträge verwenden dieselben Eingabepixel, dieselbe Maske, denselben
Prompt und dieselben übrigen Parameter. Sie laufen **nacheinander** über dieselbe
Pipeline; es werden keine drei Modelle geladen und keine Kandidaten aufeinander
aufgebaut. Die zusätzliche Laufzeit entspricht drei Generierungen mit jeweiligem
Übertragungs-/Speicheraufwand. Es gibt keine automatische Qualitätsrangfolge.
Ein Seed ist eine reproduzierbare Einstellung innerhalb derselben Umgebung,
keine Garantie für identische Bilder auf anderer Hardware/Software.

Bei einem Verbindungsfehler werden fertige Kandidaten behalten. Weitere Seeds
werden nicht blind gestartet und der ungewisse Auftrag nicht automatisch
wiederholt. Fehler stehen im Gruppenbericht. Keine Teilantwort wird als Erfolg
oder automatische Übernahme ausgegeben.

### Ohne Tunnel: ein Dreierpaket für Colab

1. Bild, Maske und Prompt wie oben vorbereiten und bestätigen.
2. **Drei Testpakete für Colab exportieren** → `seed-requests.zip` herunterladen.
3. Das aktualisierte
   [manuelle Notebook](../../notebooks/appearance/appearance_inpainting.ipynb)
   in Colab ausführen. Beim Upload genau dieses eine ZIP wählen.
4. Das Notebook validiert alle drei Anfragen vor dem Modellladen und verwendet
   eine Pipeline nacheinander. Es lädt `seed-results.zip` herunter.
5. Bei derselben, unveränderten Laborgruppe **Drei Ergebnisse importieren**.
6. Einen Kandidaten auswählen und ausdrücklich übernehmen.

Die bisherigen Einzelpakete funktionieren weiterhin. Das Labor prüft beim Import
Bild-/Maskenhash, Seed, Prompt, alle übrigen Parameter, Dimensionen und geschützte
Pixel. Ein Ergebnis eines anderen Bildstands oder mit anderen Parametern wird
nicht übernommen. Für den ZIP-Weg ist kein Cloudflare-/ngrok-Tunnel erforderlich.

### „Noch länger“, ohne vorhandene Haare neu zu erzeugen

Im Verlängerungsmodus wird die vorhandene Haar- bzw. Augenbrauenklasse als
**geschützte Fläche** gespeichert. Nur freie Nachbarfläche wird vorgeschlagen.
Bei Haaren werden Gesichtsklassen zusätzlich aus dem automatischen Vorschlag
ausgespart; bei Augenbrauen Auge/Nase/Mund und Kopfhaar. Die Erweiterung ist in
Bildpixeln einstellbar; für Augenbrauen auf 32 Pixel begrenzt.

Das Modell sieht den vorhandenen Haarbereich als Kontext, darf dessen erkannte
Pixel aber nicht ersetzen. Der Server lehnt eine nachträglich über diese Fläche
gemalte Bearbeitungsmaske ab – auch bei erneutem Bestätigungsversuch. Die
geschützten Haare sind als weiße Maske sichtbar. Nach Auswahl und Übernahme wird
beim nächsten Vorschlag neu segmentiert, sodass auch die neu entstandenen Haare
zum geschützten Bestand werden können.

Diese Zusicherung gilt für die **erkannte und geprüfte Fläche**, nicht für jede
möglicherweise übersehene einzelne Strähne. Fehlende Strähnen im Maskeneditor
vom Editieren ausnehmen. Pixelgenauer Bestandsschutz garantiert außerdem noch
keinen optisch nahtlosen Anschluss der neuen Haare. Das ist ein Bildqualitätstest.
Über den Bildrand hinaus ist dieser Modus kein Outpainting; ein größerer
Bildträger wäre dafür zusätzlich erforderlich.

Bei einer kompletten Frisuränderung darf die alte Haarfläche bearbeitet werden.
Das ist ein eigener Modus und muss bewusst neu vorbereitet werden.

## Modelle und faire Vergleiche

Die laufende Pipeline bleibt `diffusers/stable-diffusion-xl-1.0-inpainting-0.1`.
Brillen-/Hut- und Narbenaufträge sind vorbereitete Versuche, keine bereits
nachgewiesenen Fähigkeiten. Die [Modellrecherche](MODELLE_UND_VERGLEICH.md)
trennt Referenzfrisuren, Text-Inpainting und Entfernungsmethoden.

Für Rohbilder anderer Modelle ist ein unabhängiger Vergleich vorbereitet:

```powershell
.venv/Scripts/python.exe -m src.experimental_lab.compare_models --request request.zip --candidate modell_resultat.png --model-label "Modell und Revision"
```

Bei einem Dreierpaket zusätzlich einen enthaltenen `--seed 42` angeben. Der
Vergleich lädt keine Gewichte. Er speichert die rohe Ausgabe, zählt deren
Änderungen außerhalb der Maske und speichert zusätzlich ein geschütztes Composite
mit Original/Ergebnis/Differenz. Unterschiedliche Auflösungen werden abgelehnt.
So werden globale Nebenänderungen eines Modells nicht durch Compositing verborgen.
Modellname/Seed sind bei externen PNGs Angaben des Experimentators, kein
unabhängiger Nachweis. Das Vergleichs-ZIP ist absichtlich kein als SDXL signierter
Browserimport. Neue Modelladapter brauchen einen eigenen geprüften Vertrag.

## Empfohlene erste Testreihe

| Test | Fertig, wenn |
|---|---|
| Kinnbreite, dann Kinnlänge separat | Differenz und wirksame Werte passen zum jeweils gewählten Regler. |
| Wangenbreite | Wangen ändern sich, geschützte Augen/Nase/Mund bleiben plausibel. |
| Stirn bei sichtbarem Haaransatz | Punkte stimmen mit grüner Haarüberlagerung überein; kein Hutrand als Haaransatz bestätigt. |
| Stirn mit Verdeckung / ohne Haare | Keine erfundene automatische Kontur; verständliche Ablehnung. |
| Sichtbare Ohren und verdecktes Ohr | Punkte korrigierbar, Seiten unterscheidbar, verdeckte Seite wird nicht ergänzt. |
| Drei Bartkandidaten | Verschiedene Seeds, gleiche Basis/Maske, freie Auswahl ohne automatische Übernahme. |
| Brille entfernen | Rahmen, Gläser und Schatten prüfen; Augenform und Blickrichtung separat beurteilen. |
| Brille hinzufügen | Position, Symmetrie und Nasenauflage prüfen; Fläche gegebenenfalls erweitern. |
| Haarverlängerung zweimal | Nach jeder Übernahme neue Segmentierung; geschützte Bestandspixel bleiben unverändert. |
| Augenbrauenverlängerung einseitig | Neue Haare nur an der gewählten Seite und keine globale Neuzeichnung der Braue. |
| Narbe | Nur selbst markierter Ort; keine zusätzliche Änderung anderer Gesichtszüge. |
| Verbindung abbrechen / falsches Ergebnis importieren | Keine ungewisse Wiederholung, keine falsche Übernahme; fertige Kandidaten bleiben erhalten. |

Für jede visuelle Bewertung festhalten: Bild, Maske, Prompt, Seed, Auflösung,
wirksame Parameter, Modell/Revision und gewählter Kandidat. Pixeländerungszahl
beweist eine Änderung, nicht deren semantische oder anatomische Qualität.

## Lokale Verifikation

Automatisierte Tests: `python -m unittest tests.test_experimental_lab`.
Geometrie, Maskenfreigabe, Kandidaten-Auswahl, getrennte Revisionen, Seed-Bindung,
ZIP-Rundlauf und Fehlerfälle werden mit echter Bildverarbeitung geprüft. Die
Diffusionsinferenz ist dabei ausdrücklich ersetzt.

Echte CPU-Detektion auf `05333`, `05992`, `05102`: Kinn und Wangen jeweils
vorbereitet; Stirn bei `05333`/`05102` vorbereitet, bei `05992` wegen fehlendem
Haar-/Hautkontakt abgelehnt; Ohren bei `05333` nur bildrechts, bei `05992` nur
bildlinks, bei `05102` beide. Overlays wurden visuell geprüft. Das ist eine kleine
Stichprobe, kein Landmarken-Genauigkeitsbenchmark. Ergebnisse in
`.cache/experimental_lab_check/report.json` und den zugehörigen Overlays.

Ein echter Headless-Edge-Lauf prüfte Navigation aus den manuellen Reglern,
Bildkopie, bestätigtes Warping, Punktkorrektur, Ohr-/Haaransatzansichten, drei
ersetzte Diffusionskandidaten, Auswahl und Übernahme, geschützte Haarpixel,
verfallende Freigaben, ZIP-Download und mobile Darstellung. Canvas-Auslesen war
gesperrt. Neue neuronale Inpainting-Qualität und GPU-Speicher wurden damit nicht
gemessen; dafür ist der vorbereitete echte GPU-Lauf erforderlich.

Weitere echte CPU-Maskenprüfung: `05555` erhielt **keine erkannte Brillenmaske**,
aber einen falschen Hutklassenvorschlag über schwarzen Haaren. Beide Befunde
bleiben dokumentierte Segmentierungsgrenzen, ohne bildspezifische Ausnahmen.
Entfernungsvorschläge sind deshalb als ungeprüft gekennzeichnet und benötigen
eine explizite Maskenfreigabe. Die geometrische Brillen-Erstellungsmaske auf
`05555` umfasste 9.271 Pixel. Auf `05102` wurden 40.880 Pixel freie Haarerweiterung
und 14.227 Pixel einseitige Augenbrauenerweiterung vorgeschlagen. Das sind
Maskenumfänge, keine Qualitätsbewertungen. Overlays und Bericht:
`.cache/experimental_lab_check/mask-report.json`.

Die Gesamtsuite wurde mit `python -m unittest discover -s tests` ausgeführt:
**276 von 277 Tests bestanden**. Der verbleibende bestehende Test
`test_kontext.test_diagnostic_notebook_code_syntax` verlangt leere
Ausführungszähler/Ausgaben im Kontext-Notebook. Bereits die unveränderte
HEAD-Fassung enthält dort die gespeicherten Zähler 24–35. Dieses frühere
Versuchsprotokoll wurde nicht gelöscht oder verändert, um die Prüfung grün
zu machen. Die betroffenen Labor-, Browser-, Appearance- und Vertragsprüfungen
werden zusätzlich separat ausgeführt.
Der abschließende gezielte Lauf bestand **74/74 Tests** für Labor, Browser,
Appearance, Inpainting, GPU-Transport und gemeinsamen Auftragsvertrag. Enthalten
sind 16 Laborprüfungen, darunter der Dreierlauf über echten authentifizierten
HTTP-Transport mit ausdrücklich ersetzter Diffusionsinferenz.
