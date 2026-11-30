# Schnurrbartkonturen und automatische Flächen zum Hinzufügen

30. November 2026, Branch `feature/appearance-inpainting`. `main` bleibt unangetastet.

## Ursache der beiden Probleme

Das YOLO-Modell liefert eine gemeinsame Bartklasse. Die bisherige Auswahl
„Nur Schnurrbart“ schnitt diese Maske mit einem engen Rechteck oberhalb der
Oberlippe zu. **Die sichtbaren geraden Kanten und fehlenden Spitzen kamen hier
wesentlich aus unserer Nachverarbeitung.** Ein Modellwechsel allein hätte diese
Kanten nicht beseitigt. Am vorhandenen Schnurrbartbild blieben von 18.275 Pixeln
nach Lippenschutz nur 13.105 Pixel im rechteckigen Ausschnitt übrig.

Auf einem bartlosen Gesicht ist eine leere Segmentierung dagegen korrekt:
Es gibt keine vorhandenen Barthaare zu erkennen. Für neue Haare brauchen wir
eine vorgeschlagene **Bearbeitungsfläche**, keine angebliche Erkennung.
Sie bestimmt den erlaubten Änderungsbereich, nicht die endgültige Bartform.

## Umgesetzt

**Vorhandenen Bart erkennen:** Das vortrainierte Modell bleibt unverändert.
Für Schnurrbart werden tatsächlich vorhergesagte Haarpixel über der zentralen
Oberlippe als Startpunkte verwendet. Von diesen Punkten wird innerhalb der
vorhergesagten Maske in acht Nachbarschaftsrichtungen zu zusammenhängenden
Haarpixeln gewachsen. Eine großzügige, weich begrenzte ovale Umgebung begrenzt
das Wachstum, falls der Schnurrbart mit einem Vollbart verbunden ist. Einzelne
Wangenflächen ohne zentrale Oberlippenhaare reichen nicht als Start aus.
Die Ausgabe übernimmt die Modellkontur statt eines Rechtecks.

Ohne Randzugabe werden keine zusätzlichen Hautpixel freigegeben. Beim bisherigen
Testbild enthält „Nur Schnurrbart“ nun dieselben 18.275 Pixel wie die vollständige
Bartmaske nach Lippenschutz; die erkannte Spitze bleibt erhalten. Das ist eine
Messung der Übereinstimmung mit der vorhandenen Modellmaske, kein Beweis, dass
jedes echte Barthaar korrekt erkannt wurde.

**Fläche zum Hinzufügen erstellen:** Ein zusätzlicher Generator verwendet nur
MediaPipe-Landmarken. Für Schnurrbart entsteht eine abgerundete Fläche aus glatten
Kurven zwischen Nasenunterseite und Oberlippe mit seitlichem Spielraum. Für Bart
ohne Schnurrbart wird ein Bereich entlang von Wangen und Kiefer angelegt;
„Gesamter Bart“ kombiniert beide Flächen. Kopfneigung, Mundgröße und individuelle
Landmarken gehen in die Platzierung ein. Es wird kein YOLO-Modell geladen,
kein Bild klassifiziert und keine vorhandene Behaarung vorausgesetzt.

Die **Größe der Bearbeitungsfläche** ist zwischen 75 und 150 Prozent einstellbar.
Das ist ein geometrischer Entwurf, keine gelernte Aussage über die gewünschte
Frisur. Der Pinsel und Radierer bleiben für die gewünschte Bartform notwendig,
wenn der Vorschlag nicht passt. Die Lippen werden ausgespart.

**Randzugabe:** Für beide Modi gibt es zusätzlich 0–20 Bildpixel Erweiterung,
standardmäßig 0. Damit kann man etwa beim Entfernen einen kleinen Saum um
erkannte Haare zulassen. Sie erweitert die echte Bearbeitungsfreigabe ausdrücklich;
die Konfidenzschwelle tut dies nicht. Der Lippenschutz wird nach der Erweiterung
erneut angewendet. Weiche Ränder bleiben innerhalb der so freigegebenen Fläche.

**Aufgabenwahl:** Das neue Preset „Schnurrbart hinzufügen“ enthält eine passende
englische Beschreibung und wählt automatisch den Erstellungsmodus sowie den
Schnurrbartbereich. „Bart hinzufügen“ wählt die gesamte neue Bartfläche,
„Bart entfernen“ die Erkennung vorhandener Haare. Bei manueller Änderung von
Maskenzweck oder Bartbereich werden die Bart-Presets passend angepasst. Eine
eigene Beschreibung unter der Aufgabe „Eigene Beschreibung“ bleibt erhalten.

Die erzeugte Fläche wird in der Vorschau und in JSON als `purpose: create`
kenntlich gemacht. Erkannte Haare tragen `purpose: detect`. Der Standard für
Aufrufe ohne Modus bleibt `detect`; ein fehlender Bart löst dort weiterhin eine
Fehlermeldung aus. Es gibt keinen stillen Wechsel zwischen beiden Verfahren.

## Ausprobieren

1. Appearance-Server beenden und neu starten:
   `.venv/Scripts/python.exe -m src.appearance`.
2. `http://127.0.0.1:8766` mit `Strg+F5` neu laden, bartloses Gesicht hochladen.
3. Unten **Schnurrbart hinzufügen** wählen. Oben wird automatisch **Bart /
   Schnurrbart**, **Fläche zum Hinzufügen erstellen**, **Nur Schnurrbart** ausgewählt.
4. **Bearbeitungsfläche erstellen** drücken. Rote Fläche prüfen, gegebenenfalls
   Größe verändern und erneut erstellen oder mit Pinsel/Radierer korrigieren.
5. **Testpaket für Colab erstellen**. Für das neue Preset das aktualisierte
   `appearance_inpainting.ipynb` über den Link auf der Seite herunterladen.
   Ältere Notebooks enthalten einen Paketloader ohne `add_moustache` und weisen
   dieses neue Preset zurück. Bereits geladene SDXL-Pipelines können beim
   Ausführen des aktualisierten Codes in derselben Laufzeit wiederverwendet werden.
6. Paket in Colab bearbeiten und Ergebnis wie bisher importieren.

Für vorhandene Schnurrbärte stattdessen **Vorhandenen Bart erkennen**, **Nur
Schnurrbart**, **Maske automatisch bestimmen** verwenden. Für kleine fehlende
Randbereiche kann anschließend eine geringe Randzugabe getestet werden.

Die Flächenerstellung fügt selbst noch keine Haare hinzu. Dafür bleibt SDXL
zuständig. „Farbe anwenden“ auf bartloser Haut würde lediglich die Haut einfärben;
die Oberfläche verweist bei generierten Flächen deshalb auf den Colab-Export.

## Prüfung und Grenzen

30 automatisierte Tests für Appearance, Bartmasken und Inpainting bestanden.
Die fünf ergänzten Prüfungen behandeln zusammenhängende Schnurrbartspitzen ohne
Wangenverwechslung, Flächenerstellung ohne Bartdetektor, Abhängigkeit nur von
Landmarken statt Haarpixeln, Größe und Kopfrotation, explizite Randzugabe mit
Lippenschutz, ungültige Einstellungen sowie einen durch den echten Paketloader
validierten `add_moustache`-Auftrag.

```powershell
.venv/Scripts/python.exe -m unittest tests.test_beard_segmentation tests.test_appearance tests.test_appearance_inpainting
```

Ein echter Edge-Browserlauf verwendete MediaPipe auf dem bartlosen Bild aus
`data/add_brown_hair_girl.zip`: Der Vorschlag enthielt 17.690 Pixel; bei 130 Prozent
Größe 24.847 Pixel. Dabei wurde kein YOLO-Modell geladen und das Arbeitsbild
blieb unverändert. Die größere Fläche wurde als echtes Testpaket heruntergeladen
und samt Hash durch `load_request` geprüft. Erkennung auf derselben bartlosen
Haut wurde weiterhin abgewiesen. Auf dem vorhandenen Schnurrbartbild wurde das
echte YOLO geladen und die neue Schnurrbartmaske entsprach der vollständigen
erkannten Bartkontur mit 18.275 Pixeln. Keine JavaScript-Fehler, auch bei
absichtlich gesperrtem Canvas-Auslesen/-Export.

Der warme Flächengenerator einschließlich MediaPipe und Browserübertragung
brauchte im Test etwa 3 Sekunden, der erste Aufruf rund 12 Sekunden. Das sind
Messungen dieses Rechners. Ein neues SDXL-Bild wurde lokal nicht erzeugt;
die Qualität des neu hinzugefügten Schnurrbartes muss weiterhin in Colab geprüft
werden. Original-ZIPs wurden ausschließlich gelesen. Vergleichsbilder und
temporäre Browserproben liegen in `.cache/beard-segmentation/v3/`.

Die YOLO-Kontur selbst kann weiterhin grob sein oder dünne/helle Haare auslassen.
Getrennte Schnurrbartspitzen ohne Verbindung zu den Startpixeln können fehlen;
bei verbundenen Vollbärten bleibt die geometrische Abgrenzung eine Näherung.
Profil, Verdeckung und ungenaue Landmarken beeinträchtigen beide Verfahren.
Größere Generierungsflächen erlauben dem Inpainting auch mehr Änderungen an der
angrenzenden Haut. Maske und Bilddifferenz deshalb vor Übernahme prüfen.
