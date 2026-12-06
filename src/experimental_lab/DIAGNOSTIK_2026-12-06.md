# Masken, Rohbild und Endergebnis vergleichen

## Zweck

Veränderte Pixel beweisen nicht, dass die gewünschte Eigenschaft erzeugt wurde.
Die neue Ansicht trennt Maskenwahl, Modellgenerierung und Maskenüberblendung.
Sie verbessert die Diagnose; sie behauptet keine bessere SDXL-Generierungsqualität.

Der sinnvolle Prüfweg für den Prototyp ist eine einzelne Eigenschaft mit einem
passenden Werkzeug und einem kontrollierten Bildvergleich. Geometrie, Farbe und
generative Ergänzungen werden getrennt bewertet. Die Sprache kann auf geprüfte
Werkzeuge aufsetzen; ein gültiger JSON-Auftrag allein macht die Bildänderung
nicht zuverlässig. Zielmerkmal, unerwünschte Änderungen und Laufzeit sind
getrennte Bewertungskriterien.

## Was im Browser sichtbar ist

Oben stehen Original, **aktuelle Maske**, **Modellvorschlag**, Endergebnis und
Differenz zum Original. Die aktuelle Maske zeigt dieselben Graustufenwerte wie
der Maskeneditor: rot über dem Arbeitsbild oder schwarz-weiß. Pinsel, Radieren,
Import und automatische Vorschläge aktualisieren auch die obere Ansicht.
Ihr Anzeigeschalter ist unabhängig vom Schalter im Maskeneditor. Canvas wird
nur zur Anzeige verwendet und nie als Quelle für Modellpixel ausgelesen.

**Verwendete Maske und Arbeitsbild dieses Ergebnisses** zeigt unveränderliche
Dateien des angezeigten Laufs samt Schritt-Differenz. Eine spätere
Maskenkorrektur verändert diese Bilder nicht. Die aktuelle obere Maske weist
auf eine Abweichung zur Ergebnismaske hin. Dadurch wird eine neue Maske nicht
versehentlich als Ursache eines älteren Ergebnisses dargestellt.

**Modellvorschlag** ist die Ausgabe vor unserer letzten Maskenüberblendung,
bereits auf die ursprüngliche Ausschnittgröße zurückskaliert und an der
richtigen Bildposition eingesetzt. Außerhalb des Modell-Ausschnitts stammt
dieses Vergleichsbild aus dem Arbeitsbild.

**Genauer SDXL-Ausschnitt** zeigt zusätzlich das tatsächlich an die Pipeline
übergebene Bild, die binäre Modellmaske und die dekodierte RGB-Ausgabe in
Modellauflösung. „Roh“ bedeutet vor unserer Größenanpassung und Überblendung;
es sind keine latenten Tensoren oder einzelnen Denoising-Schritte.

Jede Seed-Karte zeigt Modellvorschlag und Endergebnis nebeneinander. Auswahl
zeigt oben die Details dieses Seeds. Übernommen wird ausschließlich `result.png`.
Bei Warping/Farbkorrektur gibt es keine SDXL-Rohbild-Ausgabe. Neue Uploads und
Reset verwerfen alte Zuordnungen. Ältere Ergebnisarchive bleiben verwendbar,
kennzeichnen aber ausdrücklich das fehlende Rohbild. Es wird nicht aus einem
bereits maskierten Ergebnis zurückgerechnet oder erfunden.

## Dateien und Prüfung

SDXL-Vorbereitung **Version 4**, Diagnosevertrag **Version 1**. Zusätzlich zu
`base.png`, `mask.png`, `overlay.png` und `result.png` werden gespeichert:

| Datei | Inhalt |
|---|---|
| `inference_image.png` | Tatsächlich übergebener Bildausschnitt inklusive Padding |
| `inference_mask.png` | Tatsächlich übergebene binäre Maske mit gesperrtem Padding |
| `model_output.png` | RGB-Ausgabe in Modellauflösung vor unserer Nachbearbeitung |
| `raw_candidate.png` | Ausgerichteter Vorschlag vor der Maskenüberblendung |

Die Dateien sind einzeln herunterladbar und im vollständigen Ergebnis-ZIP
enthalten. Direkter GPU-Transport und Einzel-/Dreierpaketweg übertragen diese
Diagnosen. Ein Manifest in `request.json` bindet Abmessungen, Farbmodus und
Pixelhash. Der Import prüft vollständige Dateien, gültige Ausschnittgrenzen,
Modelleingaben, Ableitung des ausgerichteten Vorschlags aus der nativen Ausgabe
und die tatsächliche Maskenüberblendung. Unvollständige/veränderte Diagnosen
werden verworfen. Ein Dateihash ist ein Konsistenznachweis innerhalb des Pakets,
kein unabhängiger Nachweis der ausgeführten Modellgewichte.

Messwerte zeigen Änderungen im Rohbild insgesamt und außerhalb der Maske,
durch die Überblendung veränderte Rohbildpixel sowie teiltransparente
Maskenpixel. Das sind keine semantischen Erfolgskriterien. Die Statusmeldung
sagt deshalb **Bild generiert** und fordert zur inhaltlichen Prüfung auf.
Diagnosebilder erweitern weder die Bearbeitungsfreigabe noch die Übernahme.

## Fehler einordnen und erneut testen

1. Fehlt das gewünschte Merkmal schon im nativen Rohbild, Modelleingabe,
   Auflösung, Prompt, Parameter und Modellfähigkeit prüfen.
2. Ist es im Rohbild vorhanden, im Endergebnis aber unvollständig, die
   verwendete Maske prüfen: Schwarz erhält das Original, Grau mischt es zurück.
3. Werden im Rohbild andere Merkmale verändert, im Endergebnis aber bewahrt,
   greift der finale Pixelschutz. Daraus folgt keine allgemeine Identitätstreue
   innerhalb der weißen Maske.
4. Für Vergleiche Bild, Maske und Parameter fixieren und dieselben wenigen
   Seeds verwenden. Fachlich getrennt bewerten: Zielmerkmal erreicht,
   unerwünschte Änderungen, Maskengrenzen und Laufzeit.

Lokalen Server neu starten und Browserseite neu laden. Für neue Rohbilder das
aktuelle `notebooks/appearance/appearance_gpu_service.ipynb` ausführen;
alternativ `appearance_inpainting.ipynb` für ZIPs. Auch die Modellzelle erneut
ausführen: Die neue Engine übernimmt dabei die bereits geladene SDXL-Pipeline,
anstatt deren Gewichte doppelt zu laden. Ein älterer Dienst wird als ohne
Rohbilddiagnose gekennzeichnet.

## Nachweise

**72 gezielte Tests bestanden:** Diagnosedateien, manipulierte/unvollständige
Pakete, alte Ergebnisse, unabhängige Überblendungsprüfung, Übernahme nur des
Endergebnisses, unveränderlicher Masken-Endpunkt, GPU-HTTP-Transport,
Einzel-/Dreierpakete, Browser und vorhandene Masken-/Bildpfade.

Ein echter Headless-Edge-Lauf prüfte Zeichnen, obere Grau-/Overlaymaske ohne
Canvas-Auslesen, drei Rohbild-/Endergebnispaarungen, Detailansicht des gewählten
Seeds, unveränderliche Ergebnismaske nach weiteren Pinselstrichen, keine alten
Rohbilder nach Farbkorrektur/Reset sowie mobile Breite. Die neuronale
Diffusionsinferenz war ausdrücklich ersetzt. Kein neuer semantischer
GPU-Qualitätsnachweis für Bart, Brille oder Frisur.
